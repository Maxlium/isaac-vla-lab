"""Local Damped Least Squares (DLS) Cartesian IK executor and sphere-obstacle clearance math.

Module Flow:
    [8D Reference Step: (x, y, z, qx, qy, qz, qw, gripper) + optional 6D cuRobo q_ref]
        ├── If q_ref is None: solve 6-DoF joint target via DLS Jacobian inverse
        ├── Concatenate 7D native action [q_0..q_5, gripper_+-1] -> env.step()
        └── Post-step safety checks:
            ├── Arm & non-finger hand contact forces <= 0.5 N
            ├── Gripper collider AABB clearance above table surface (z = 0.75 m)
            ├── Conservative cuRobo sphere-vs-cuboid clearance & constraint feasibility
            └── TCP tracking (<= 3 cm) and joint tracking (<= 0.15 rad)
"""

from __future__ import annotations

import itertools
from typing import Any

import torch
from isaaclab.utils.math import quat_apply

from ..envs.robot import ARM_JOINTS, FINGERS, RobotiqTaskSpaceActionsCfg, tcp_pose_b
from ..envs.state import quaternion_geodesic_angle
from .urdf_builder import ARM_LINKS


def sphere_box_clearance(
    spheres: torch.Tensor,
    world_boxes: dict[str, dict[str, Any]],
) -> float:
    """Compute the minimum signed distance (meters) between active robot spheres and AABB obstacles.

    Args:
        spheres: Float tensor of shape ``(K, 4)`` in ``robot_base`` coordinates where each
            row is ``[x_m, y_m, z_m, radius_m]``. Rows with ``radius <= 0`` (e.g., disabled
            carried-object placeholder) are ignored.
        world_boxes: Mapping of obstacle names to ``{"dims": [sx, sy, sz], "pose": [x, y, z, ...]}``
            axis-aligned cuboids expressed in the ``robot_base`` frame (meters).

    Returns:
        Minimum signed surface-to-surface clearance in meters across all active sphere-box pairs
        (negative values indicate penetration).
    """
    active_spheres = spheres[spheres[:, 3] > 0]
    min_clearance = float("inf")
    for box in world_boxes.values():
        center = active_spheres.new_tensor(box["pose"][:3])
        half_extents = active_spheres.new_tensor(box["dims"]) / 2.0
        delta = (active_spheres[:, :3] - center).abs() - half_extents
        signed_dist = (
            delta.clamp_min(0.0).norm(dim=-1)
            + delta.amax(dim=-1).clamp_max(0.0)
            - active_spheres[:, 3]
        )
        min_clearance = min(min_clearance, float(signed_dist.min().item()))
    return min_clearance


class MotionExecutor:
    """Task-agnostic low-level motion executor combining cuRobo waypoints and local DLS IK."""

    def __init__(
        self,
        env: Any,
        planner: Any,
        link_geometry: dict[str, list[dict[str, Any]]] | None = None,
    ) -> None:
        """Initialize joint indices, DLS IK solver, and gripper table-clearance vertices.

        Args:
            env: Active single-environment Isaac Lab instance.
            planner: Initialized cuRobo ``MotionGen`` instance on ``cuda:0``.
            link_geometry: Optional per-link collider AABB dictionary from
                :func:`inspect_usd_robot_geometry` used to check hand-to-table clearance.
        """
        from isaaclab.envs.mdp.actions.task_space_actions import (
            DifferentialInverseKinematicsAction,
        )

        self.env = env
        self.planner = planner
        self.robot = env.scene["robot"]
        self.arm_joint_ids = [self.robot.joint_names.index(name) for name in ARM_JOINTS]

        self.actions: list[torch.Tensor] = []
        self.tcp_references: list[torch.Tensor] = []
        self.traces: list[dict[str, Any]] = []

        # Local DLS IK solver computes 6D joint targets without mutating the 7D joint env interface.
        self.local_ik = DifferentialInverseKinematicsAction(RobotiqTaskSpaceActionsCfg().arm, env)
        self.allowed_finger_contact: bool = False
        self.world: dict[str, dict[str, Any]] = {}

        self.hand_corners: dict[str, torch.Tensor] = {}
        for link_name, shapes in (link_geometry or {}).items():
            if link_name in ARM_LINKS or link_name == "base_link":
                continue
            corners = [
                pt for shape in shapes for pt in itertools.product(*zip(shape["min"], shape["max"]))
            ]
            if corners:
                self.hand_corners[link_name] = torch.tensor(
                    corners, dtype=torch.float32, device=env.device
                )

    def current_arm_q_cuda(self) -> torch.Tensor:
        """Return measured 6-DoF arm joint positions ``(1, 6)`` in radians on ``cuda:0``."""
        return self.robot.data.joint_pos.torch[:, self.arm_joint_ids].to("cuda:0")

    def step(
        self,
        tcp_action_8d: torch.Tensor,
        phase_label: str,
        reference_q: torch.Tensor | None = None,
        collision_check: bool = True,
    ) -> dict[str, Any]:
        """Execute one control tick using either a cuRobo joint waypoint or local DLS IK.

        Args:
            tcp_action_8d: Float tensor of shape ``(1, 8)`` in ``robot_base`` coordinates:
                ``[x_m, y_m, z_m, qx, qy, qz, qw, gripper_cmd]`` where ``gripper_cmd`` is ``+1`` or ``-1``.
            phase_label: Symbolic phase name (e.g., ``"planned_approach"`` or ``"descend_grasp"``).
            reference_q: Optional ``(1, 6)`` cuRobo joint position target in radians. When
                provided, it is sent directly to preserve the planned joint branch; when ``None``,
                local DLS IK computes the 6D joint target from ``tcp_action_8d[:, :7]``.
            collision_check: Whether to verify conservative cuRobo sphere-obstacle clearance on
                the post-step configuration. Physical contact and table-crossing guards always run.

        Returns:
            Diagnostic dictionary recording TCP/joint tracking errors, contact forces, and clearances.

        Raises:
            RuntimeError: If simulation stops, states become non-finite, forbidden contact or
                table penetration occurs, or tracking error exceeds physical safety bounds.
        """
        if not self.env.sim.is_running():
            raise RuntimeError("Simulation terminated before motion execution completed.")

        # --- Stage 1: Resolve 6-DoF joint target and step the 7D simulation interface ---
        if reference_q is None:
            self.local_ik.process_actions(tcp_action_8d[:, :7])
            desired_pos, desired_quat = self.local_ik._compute_frame_pose()
            joint_target = self.local_ik._ik_controller.compute(
                desired_pos,
                desired_quat,
                self.local_ik._compute_frame_jacobian(),
                self.robot.data.joint_pos.torch[:, self.arm_joint_ids],
            )
        else:
            joint_target = reference_q.to(self.env.device)

        native_joint_action = torch.cat((joint_target, tcp_action_8d[:, -1:]), dim=-1)
        self.env.step(native_joint_action)

        # --- Stage 2: Measure post-step pose, contact forces, and table clearance ---
        actual_tcp = tcp_pose_b(self.env)
        if (
            not torch.isfinite(self.robot.data.joint_pos.torch).all()
            or not torch.isfinite(actual_tcp).all()
        ):
            raise RuntimeError("Non-finite robot joint or TCP state encountered.")

        arm_force_n = float(
            self.env.scene["arm_contact"].data.net_forces_w_history.torch.norm(dim=-1).max().item()
        )
        hand_sensor = self.env.scene["hand_contact"]
        hand_forces = hand_sensor.data.net_forces_w_history.torch.norm(dim=-1).amax(dim=(0, 1))
        forbidden_hand_ids = [
            idx
            for idx, name in enumerate(hand_sensor.body_names)
            if not (self.allowed_finger_contact and name in FINGERS)
        ]
        forbidden_hand_force_n = float(
            hand_forces[:, forbidden_hand_ids].max().item()
            if hand_forces.ndim == 2
            else hand_forces[forbidden_hand_ids].max().item()
        )

        trace_row: dict[str, Any] = {
            "label": phase_label,
            "tcp_error_m": float((actual_tcp[:, :3] - tcp_action_8d[:, :3]).norm().item()),
            "rotation_error_rad": float(
                quaternion_geodesic_angle(actual_tcp[:, 3:], tcp_action_8d[:, 3:7]).item()
            ),
            "arm_contact_force_N": arm_force_n,
            "forbidden_hand_contact_force_N": forbidden_hand_force_n,
            "actual_q": self.current_arm_q_cuda()[0].cpu().tolist(),
            "tcp": actual_tcp[0].cpu().tolist(),
        }

        table_top_z = float(self.env.settings.get("table_top_z_m", 0.75))
        min_table_clearance = 1.0
        for link_name, local_corners in self.hand_corners.items():
            link_pose_w = self.robot.data.body_link_pose_w.torch[
                0, self.robot.body_names.index(link_name)
            ]
            world_vertices = (
                quat_apply(link_pose_w[3:].expand(len(local_corners), -1), local_corners)
                + link_pose_w[:3]
            )
            min_table_clearance = min(
                min_table_clearance, float(world_vertices[:, 2].min().item()) - table_top_z
            )

        trace_row["gripper_mesh_aabb_table_clearance_m"] = min_table_clearance
        if min_table_clearance < -0.001:
            raise RuntimeError(f"Gripper geometry crossed the tabletop surface: {trace_row}")

        if reference_q is not None:
            trace_row["joint_tracking_error_rad"] = float(
                (self.current_arm_q_cuda() - reference_q).abs().max().item()
            )

        # --- Stage 3: Verify conservative planning-world clearance when active ---
        if collision_check and self.world and self.planner is not None:
            q_now = self.current_arm_q_cuda()
            spheres = self.planner.kinematics.get_state(q_now).link_spheres_tensor[0]
            trace_row["min_world_clearance_m"] = sphere_box_clearance(spheres, self.world)
            if trace_row["min_world_clearance_m"] < -0.001:
                raise RuntimeError(
                    f"Conservative robot spheres penetrated a planning obstacle: {trace_row}"
                )
            feasible = bool(
                self.planner.rollout_fn.rollout_constraint(
                    q_now.unsqueeze(1), use_batch_env=False
                ).feasible.all()
            )
            trace_row["actual_constraints_feasible"] = feasible
            if not feasible:
                raise RuntimeError(f"Measured arm configuration violated c-space constraints: {trace_row}")

        self.actions.append(native_joint_action[0].cpu().clone())
        self.tcp_references.append(tcp_action_8d[0].cpu().clone())
        self.traces.append(trace_row)

        contact_limit = float(self.env.settings.get("contact_force_max_N", 0.5))
        if arm_force_n > contact_limit or forbidden_hand_force_n > contact_limit:
            raise RuntimeError(f"Forbidden arm/palm physical contact exceeded {contact_limit} N: {trace_row}")
        if trace_row["tcp_error_m"] > 0.03:
            raise RuntimeError(f"TCP tracking error exceeded 3 cm: {trace_row}")
        if reference_q is not None and trace_row["joint_tracking_error_rad"] > 0.15:
            raise RuntimeError(f"Joint tracking error exceeded 0.15 rad: {trace_row}")

        return trace_row

    def hold_pose(
        self,
        pose_b_7d: torch.Tensor,
        num_steps: int,
        gripper_cmd: float = 1.0,
        phase_label: str = "hold",
        collision_check: bool = True,
    ) -> None:
        """Command a stationary base-frame TCP pose and gripper state for ``num_steps`` ticks.

        Args:
            pose_b_7d: Target ``(1, 7)`` TCP pose ``[x, y, z, qx, qy, qz, qw]`` in ``robot_base``.
            num_steps: Number of environment control steps to hold (e.g., ``16`` steps = ``1.6 s`` at 10 Hz).
            gripper_cmd: ``+1.0`` to open or ``-1.0`` to close. Defaults to ``+1.0``.
            phase_label: Motion phase label recorded for each tick.
            collision_check: Whether to run conservative planning-sphere checks during the hold.
        """
        cmd_8d = torch.cat((pose_b_7d, pose_b_7d.new_tensor([[float(gripper_cmd)]])), dim=-1)
        for _ in range(num_steps):
            self.step(cmd_8d, phase_label, collision_check=collision_check)
