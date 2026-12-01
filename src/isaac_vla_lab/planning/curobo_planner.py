"""cuRobo forward kinematics, MotionGen obstacle world management, and trajectory execution.

Quaternion Boundary Convention:
    All project modules represent rotations as ``[qx, qy, qz, qw]`` (``xyzw``).
    cuRobo internally expects ``[qw, qx, qy, qz]`` (``wxyz``). Conversions are strictly
    encapsulated inside :class:`JointFKModel` and :func:`plan_and_execute_joint_trajectory`.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from ..envs.robot import ARM_JOINTS, tcp_pose_b
from ..envs.state import quaternion_geodesic_angle


class JointFKModel:
    """GPU-accelerated cuRobo forward kinematics model converting 6D joint angles to ``xyzw`` TCP poses."""

    def __init__(self, curobo_robot_cfg: dict[str, Any]) -> None:
        """Initialize ``CudaRobotModel`` on ``cuda:0`` from a derived robot configuration.

        Args:
            curobo_robot_cfg: Robot dictionary returned by :func:`derive_curobo_robot_from_usd`.
        """
        import isaaclab_mimic  # noqa: F401 - Load Warp compatibility shim prior to cuRobo
        from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel, CudaRobotModelConfig
        from curobo.types.base import TensorDeviceType

        self.model = CudaRobotModel(
            CudaRobotModelConfig.from_data_dict(
                curobo_robot_cfg, TensorDeviceType(device=torch.device("cuda:0"))
            )
        )
        if self.model.joint_names != ARM_JOINTS:
            raise ValueError(f"cuRobo joint order {self.model.joint_names} != {ARM_JOINTS}")
        self.joint_limits_cpu = self.model.get_joint_limits().position.cpu()

    def __call__(self, joint_positions: torch.Tensor | Any) -> torch.Tensor:
        """Compute ``robot_base`` TCP poses ``(N, 7)`` in ``xyzw`` order for ``N`` joint configurations.

        Args:
            joint_positions: Array-like or tensor of shape ``(N, 6)`` in radians ordered by ``ARM_JOINTS``.

        Returns:
            CPU float32 tensor of shape ``(N, 7)`` ordered as ``[x_m, y_m, z_m, qx, qy, qz, qw]``.

        Raises:
            ValueError: If any joint value is non-finite or outside URDF joint position limits.
        """
        q = torch.as_tensor(joint_positions, dtype=torch.float32).reshape(-1, 6)
        if (
            not torch.isfinite(q).all()
            or (q < self.joint_limits_cpu[0] - 1e-5).any()
            or (q > self.joint_limits_cpu[1] + 1e-5).any()
        ):
            raise ValueError("Joint configuration is non-finite or outside fixed URDF joint limits.")

        with torch.inference_mode():
            kin_state = self.model.get_state(q.to("cuda:0"))
            # Reorder cuRobo's wxyz quaternion [0,1,2,3] -> project xyzw [1,2,3,0].
            quat_xyzw = kin_state.ee_quaternion[:, [1, 2, 3, 0]]
            return torch.cat((kin_state.ee_position, quat_xyzw), dim=-1).cpu()


def create_curobo_planner(
    curobo_robot_cfg: dict[str, Any],
    obstacle_boxes: dict[str, dict[str, Any]],
    interpolation_dt_s: float,
) -> Any:
    """Instantiate a cuRobo ``MotionGen`` planner for collision-free joint trajectory synthesis.

    Args:
        curobo_robot_cfg: Derived UR5e + Robotiq configuration dictionary.
        obstacle_boxes: Cuboid obstacle dictionary in ``robot_base`` coordinates (meters and
            ``wxyz`` pose quaternions, e.g., ``{"dims": [sx, sy, sz], "pose": [x, y, z, 1, 0, 0, 0]}``).
        interpolation_dt_s: Trajectory optimization interpolation step in seconds (e.g., ``0.04``
            for scripted planning prior to retiming, or ``0.1`` for direct 10 Hz SkillGen waypoints).

    Returns:
        Configured ``MotionGen`` instance allocated on ``cuda:0``.
    """
    import isaaclab_mimic  # noqa: F401 - Load Warp compatibility shim prior to cuRobo
    from curobo.geom.sdf.world import CollisionCheckerType
    from curobo.types.base import TensorDeviceType
    from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

    motion_cfg = MotionGenConfig.load_from_robot_config(
        curobo_robot_cfg,
        {"cuboid": obstacle_boxes},
        TensorDeviceType(device=torch.device("cuda:0")),
        use_cuda_graph=False,
        collision_checker_type=CollisionCheckerType.PRIMITIVE,
        interpolation_dt=interpolation_dt_s,
        trajopt_tsteps=32,
        num_ik_seeds=24,
        num_trajopt_seeds=8,
        num_graph_seeds=8,
        collision_activation_distance=0.01,
        position_threshold=0.003,
        rotation_threshold=0.03,
    )
    return MotionGen(motion_cfg)


def update_curobo_world(planner: Any, obstacle_boxes: dict[str, dict[str, Any]]) -> None:
    """Refresh cuboid obstacle poses inside an existing cuRobo ``MotionGen`` world model.

    Args:
        planner: Active cuRobo ``MotionGen`` instance.
        obstacle_boxes: Updated cuboid obstacle dictionary in ``robot_base`` coordinates.
    """
    from curobo.geom.types import WorldConfig

    planner.update_world(WorldConfig.from_dict({"cuboid": obstacle_boxes}))


def plan_and_execute_joint_trajectory(
    executor: Any,
    target_pose_b: torch.Tensor,
    phase_label: str,
    report: dict[str, Any],
    settle_ref_steps: int = 15,
) -> dict[str, Any]:
    """Solve a collision-free cuRobo trajectory to ``target_pose_b`` and step it in simulation.

    Args:
        executor: Active ``MotionExecutor`` (or task-specific subclass) holding ``planner`` and ``env``.
        target_pose_b: Goal TCP pose tensor of shape ``(1, 7)`` in ``robot_base`` frame
            ordered as ``[x_m, y_m, z_m, qx, qy, qz, qw]`` (``xyzw``).
        phase_label: Symbolic motion stage name (e.g., ``"planned_approach"`` or ``"planned_transfer"``).
        report: Mutable episode report dictionary; appends a summary entry to ``report["plans"]``.
        settle_ref_steps: Number of post-trajectory hold ticks (in reference steps if ``executor``
            scales timing, else native ticks) to let PD tracking settle. Defaults to ``15``.

    Returns:
        Plan & execution summary dictionary recorded in ``report["plans"]``.

    Raises:
        RuntimeError: If cuRobo fails to find a feasible trajectory, any waypoint violates
            constraints, or the settled physical endpoint deviates beyond ``1 cm`` / ``5 deg``.
    """
    from curobo.types.math import Pose
    from curobo.types.state import JointState
    from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

    planner = executor.planner
    start_state = JointState.from_position(executor.current_arm_q_cuda(), joint_names=ARM_JOINTS)
    goal_cuda = target_pose_b.to("cuda:0")

    output_dt = getattr(executor, "planner_output_dt_s", None)
    dilation = 0.25 if phase_label.startswith("planned_") else 1.0

    # Convert goal quaternion from project xyzw [3,4,5,6] -> cuRobo wxyz [6,3,4,5].
    result = planner.plan_single(
        start_state,
        Pose(goal_cuda[:, :3], goal_cuda[:, [6, 3, 4, 5]]),
        MotionGenPlanConfig(
            max_attempts=3,
            enable_graph=True,
            enable_graph_attempt=1,
            time_dilation_factor=1.0 if output_dt is not None else dilation,
        ),
    )

    plan_summary: dict[str, Any] = {
        "label": phase_label,
        "status": str(result.status),
        "success": bool(result.success.item()),
        "time_dilation_factor": dilation,
    }
    report.setdefault("plans", []).append(plan_summary)
    print("[Plan]", plan_summary, flush=True)
    if not plan_summary["success"]:
        raise RuntimeError(f"cuRobo motion planning failed: {plan_summary}")

    # Resample trajectory from planner optimization dt (0.04 s) to environment control dt (0.1 s).
    if output_dt is not None:
        result.retime_trajectory(dilation, interpolation_dt=output_dt)
        plan_summary.update(
            optimization_interpolation_dt_s=executor.settings["planner_reference_dt_s"],
            execution_dt_s=output_dt,
        )

    trajectory = result.get_interpolated_plan().get_ordered_joint_state(ARM_JOINTS)
    assert abs(float(result.interpolation_dt) - executor.env.step_dt) < 1e-6

    feasible = planner.rollout_fn.rollout_constraint(
        trajectory.position.unsqueeze(1), use_batch_env=False
    ).feasible
    if not feasible.all():
        raise RuntimeError(f"Interpolated cuRobo waypoints violated constraints in '{phase_label}'.")

    # Compute FK TCP references for diagnostic logging while stepping exact planned joint angles.
    fk_state = planner.kinematics.get_state(trajectory.position)
    waypoint_poses_b = torch.cat(
        (fk_state.ee_position, fk_state.ee_quaternion[:, [1, 2, 3, 0]]), dim=-1
    ).to(executor.env.device)

    trace_start_idx = len(executor.traces)
    gripper_val = -1.0 if executor.allowed_finger_contact else 1.0
    for idx, pose_b in enumerate(waypoint_poses_b):
        cmd_8d = torch.cat((pose_b, pose_b.new_tensor([gripper_val]))).unsqueeze(0)
        executor.step(cmd_8d, phase_label, reference_q=trajectory.position[idx : idx + 1])

    executor.hold_pose(
        target_pose_b, settle_ref_steps, gripper_cmd=gripper_val, phase_label=f"{phase_label}_settle"
    )

    actual_end = tcp_pose_b(executor.env)
    plan_summary.update(
        waypoints=len(waypoint_poses_b),
        position_error_m=float((actual_end[:, :3] - target_pose_b[:, :3]).norm().item()),
        rotation_error_rad=float(
            quaternion_geodesic_angle(actual_end[:, 3:], target_pose_b[:, 3:]).item()
        ),
        max_joint_tracking_error_rad=max(
            r.get("joint_tracking_error_rad", 0.0) for r in executor.traces[trace_start_idx:]
        ),
    )
    if plan_summary["position_error_m"] > 0.01 or plan_summary["rotation_error_rad"] > math.radians(5.0):
        raise RuntimeError(f"Settled endpoint exceeded 1 cm / 5 deg tolerance: {plan_summary}")

    print("[Exec]", plan_summary, flush=True)
    return plan_summary
