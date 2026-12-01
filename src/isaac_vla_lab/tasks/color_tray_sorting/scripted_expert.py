"""Scripted pick-and-place expert state machine for colored-cube tray sorting.

Execution Flowchart (10 Hz Control Clock):
    1. settle             -> Slerp wrist TCP orientation straight down (+Z down) & settle cubes
    2. planned_approach   -> cuRobo collision-free joint plan to 18 cm above target cube
    3. descend_grasp      -> Local DLS straight-line descent (<= 0.12 m/s) to cube center + 2 mm
    4. close              -> Command gripper -1 for 1.6 s to establish frictional grasp
    5. lift & lift_settle -> Local DLS straight-line lift +20 cm & verify target_grasp_metrics()
    6. planned_transfer   -> Attach carried-cube sphere & cuRobo plan to 18 cm above destination tray
    7. lower_to_tray      -> Local DLS descent to tray floor + 3.5 cm (compensated by grasp offset)
    8. release            -> Command gripper +1 for 2.0 s & detach carried-cube planning sphere
    9. retreat            -> Local +12 cm lift followed by cuRobo retreat to +18 cm
   10. verify_stability   -> Hold pose and verify placement_metrics() for >= 10 consecutive steps
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_slerp, subtract_frame_transforms

from ...envs.robot import tcp_pose_b
from ...planning.curobo_planner import plan_and_execute_joint_trajectory, update_curobo_world
from ...planning.local_ik import MotionExecutor
from .layouts import CUBE_NAMES
from .scene import (
    active_cube_scene_key,
    finger_world_contact,
    placement_metrics,
    target_cube_pose_b,
    target_grasp_metrics,
    track_non_targets,
)


def downward_grasp_orientation(initial_quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Compute a top-down TCP quaternion (``+Z`` pointing down) preserving initial horizontal yaw.

    Args:
        initial_quat_xyzw: Tensor of shape ``(N, 4)`` containing initial ``robot_base`` TCP
            quaternions in ``[qx, qy, qz, qw]`` order.

    Returns:
        Unit quaternion tensor of shape ``(N, 4)`` in ``xyzw`` order aligned in the same
        hemisphere as ``initial_quat_xyzw`` for shortest-arc SLERP.
    """
    rot_mat = matrix_from_quat(initial_quat_xyzw)
    half_yaw = torch.atan2(rot_mat[:, 1, 0], rot_mat[:, 0, 0]) / 2.0
    down_quat = torch.zeros_like(initial_quat_xyzw)
    down_quat[:, 0] = torch.cos(half_yaw)
    down_quat[:, 1] = torch.sin(half_yaw)
    return torch.where(
        (down_quat * initial_quat_xyzw).sum(dim=1, keepdim=True) < 0, -down_quat, down_quat
    )


class SortingScriptExecutor(MotionExecutor):
    """Sorting-aware motion executor adding reference-clock scaling, drop checks, and recorder hooks."""

    def __init__(
        self,
        env: Any,
        planner: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
        link_geometry: dict[str, Any],
        settings: dict[str, Any],
        safety_monitor: Any,
    ) -> None:
        """Initialize the sorting scripted executor.

        Args:
            env: Active sorting Isaac Lab environment.
            planner: Initialized cuRobo ``MotionGen`` instance.
            obstacle_boxes: Mutable ``robot_base`` obstacle dictionary shared with ``planner``.
            link_geometry: USD collider AABB dictionary for table-clearance checks.
            settings: Resolved episode scene settings dictionary.
            safety_monitor: Active ``SafetyMonitor`` recording synchronized ``(o[t], a[t], o[t+1])``.
        """
        super().__init__(env, planner, link_geometry)
        self.world = obstacle_boxes
        self.settings = settings
        self.safety_monitor = safety_monitor
        self.max_finger_world_force: float = 0.0
        self.planner_output_dt_s: float | None = (
            env.step_dt if "planner_reference_dt_s" in settings else None
        )

    def timing_steps(self, reference_steps: int) -> int:
        """Convert motion duration expressed in ``expert_reference_dt_s`` (0.04 s) ticks into 10 Hz steps."""
        ref_dt = float(self.settings.get("expert_reference_dt_s", self.env.step_dt))
        return max(1, math.ceil(reference_steps * ref_dt / self.env.step_dt - 1e-9))

    def hold_pose(
        self,
        pose_b_7d: torch.Tensor,
        reference_steps: int,
        gripper_cmd: float = 1.0,
        phase_label: str = "hold",
        collision_check: bool = True,
    ) -> None:
        """Hold ``pose_b_7d`` for ``timing_steps(reference_steps)`` environment control ticks."""
        super().hold_pose(
            pose_b_7d,
            self.timing_steps(reference_steps),
            gripper_cmd=gripper_cmd,
            phase_label=phase_label,
            collision_check=collision_check,
        )

    def step(
        self,
        tcp_action_8d: torch.Tensor,
        phase_label: str,
        reference_q: torch.Tensor | None = None,
        collision_check: bool = True,
    ) -> dict[str, Any]:
        """Step one scripted control tick, enforcing safety guards and recording observations."""
        if len(self.actions) * self.env.step_dt >= self.settings["success"]["timeout_s"]:
            raise RuntimeError("Scripted episode exceeded the 45.0 s simulated-time budget.")

        # Register current phase and TCP reference with the unified monitor before stepping.
        self.safety_monitor.set_step_context(phase_label, tcp_action_8d)
        self.safety_monitor.before_step()

        wall_start = time.monotonic()
        row = super().step(
            tcp_action_8d, phase_label, reference_q=reference_q, collision_check=collision_check
        )

        # Check finger-to-world forbidden contacts and carried-cube drop guard.
        finger_force = finger_world_contact(self.env, self.allowed_finger_contact)
        self.max_finger_world_force = max(self.max_finger_world_force, finger_force)
        row["finger_world_contact_force_N"] = finger_force
        row["cube"] = (
            self.env.scene[active_cube_scene_key(self.env)].data.root_pos_w.torch[0].cpu().tolist()
        )

        if phase_label in ("planned_transfer", "planned_transfer_settle", "lower_to_tray"):
            cube_tcp_dist = float(
                (target_cube_pose_b(self.env)[0, :3] - tcp_pose_b(self.env)[0, :3]).norm().item()
            )
            if cube_tcp_dist > self.settings["carrying_distance_max_m"]:
                raise RuntimeError(
                    f"Carried cube slipped or dropped during '{phase_label}' "
                    f"(TCP distance={cube_tcp_dist:.4f} m)."
                )

        # Record (a[t], o[t+1]) and evaluate shared safety/placement monitor.
        self.safety_monitor.after_step(self.actions[-1].unsqueeze(0).to(self.env.device))

        if hasattr(self.env, "settled_cube_poses"):
            disturb = track_non_targets(self.env)
            if (
                disturb["max_displacement_m"] > self.settings["non_target_max_displacement_m"]
                or disturb["max_rotation_rad"] > self.settings["non_target_max_rotation_rad"]
            ):
                raise RuntimeError(f"Non-target cube was disturbed during expert execution: {disturb}")

        if finger_force > self.settings["contact_force_max_N"]:
            raise RuntimeError(f"Finger contacted table/tray/non-target cube: {finger_force:.3f} N")

        if self.env.sim.has_gui:
            time.sleep(max(0.0, self.env.step_dt - (time.monotonic() - wall_start)))
        return row


def execute_sorting_scripted_episode(
    executor: SortingScriptExecutor,
    report: dict[str, Any],
) -> None:
    """Execute the full scripted pick-carry-place-retreat sequence and verify stable placement.

    Args:
        executor: Configured :class:`SortingScriptExecutor` bound to the active scene.
        report: Mutable episode report populated with grasp, plan, and placement diagnostics.

    Raises:
        RuntimeError: If grasp verification, motion planning, safety guards, or final
            10-step placement stability fails.
    """
    env = executor.env
    planner = executor.planner
    settings = executor.settings

    # --- Stage 1: Rotate wrist to top-down grasp orientation and refresh obstacle heights ---
    start_tcp_b = tcp_pose_b(env).clone()
    down_quat = downward_grasp_orientation(start_tcp_b[:, 3:])
    initial_cube_z_b = float(target_cube_pose_b(env)[0, 2].item())

    align_steps = executor.timing_steps(40)
    for step_idx in range(executor.timing_steps(50)):
        alpha = min((step_idx + 1) / align_steps, 1.0)
        interp_quat = quat_slerp(start_tcp_b[0, 3:], down_quat[0], alpha).unsqueeze(0)
        cmd = torch.cat((start_tcp_b[:, :3], interp_quat, start_tcp_b.new_tensor([[1.0]])), dim=-1)
        executor.step(cmd, "settle", collision_check=False)

    env.settled_cube_poses = {
        color: env.scene[name].data.root_pose_w.torch[0].clone()
        for color, name in CUBE_NAMES.items()
    }
    env.non_target_max_displacement = 0.0
    env.non_target_max_rotation = 0.0

    robot_root_w = env.scene["robot"].data.root_pos_w.torch[0]
    for color, name in CUBE_NAMES.items():
        if color != env.execute_color:
            rel_xyz = env.scene[name].data.root_pos_w.torch[0] - robot_root_w
            executor.world[f"cube_{color}"]["pose"][:3] = rel_xyz.cpu().tolist()
    update_curobo_world(planner, executor.world)

    # --- Stage 2: Global cuRobo approach to pre-grasp pose 18 cm above target cube ---
    grasp_xyz_b = target_cube_pose_b(env)[:, :3].clone()
    grasp_xyz_b[:, 2] += 0.002
    pre_grasp_pose_b = torch.cat(
        (grasp_xyz_b + grasp_xyz_b.new_tensor([[0.0, 0.0, 0.18]]), down_quat), dim=-1
    )
    plan_and_execute_joint_trajectory(executor, pre_grasp_pose_b, "planned_approach", report)
    executor.allowed_finger_contact = True

    def move_cartesian_line(
        goal_xyz_b: torch.Tensor,
        gripper_cmd: float,
        phase_label: str,
    ) -> None:
        """Advance TCP linearly at <= 0.12 m/s via local DLS IK until within 8 mm for 5 ref steps."""
        waypoint_xyz = tcp_pose_b(env)[:, :3].clone()
        consecutive_arrived = 0
        required_arrived = executor.timing_steps(5)

        for _ in range(executor.timing_steps(180)):
            delta = goal_xyz_b - waypoint_xyz
            step_ratio = (
                0.12 * env.step_dt / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            ).clamp(max=1.0)
            waypoint_xyz = waypoint_xyz + delta * step_ratio

            cmd = torch.cat(
                (waypoint_xyz, down_quat, waypoint_xyz.new_tensor([[float(gripper_cmd)]])), dim=-1
            )
            executor.step(cmd, phase_label, collision_check=False)

            dist_err = float((tcp_pose_b(env)[:, :3] - goal_xyz_b).norm().item())
            consecutive_arrived = consecutive_arrived + 1 if dist_err < 0.008 else 0
            if consecutive_arrived >= required_arrived:
                return
        raise RuntimeError(f"Local Cartesian linear motion timed out in phase '{phase_label}'.")

    # --- Stage 3: Descend, close jaws, lift +20 cm, and verify physical grasp ---
    move_cartesian_line(grasp_xyz_b, 1.0, "descend_grasp")
    executor.hold_pose(
        torch.cat((grasp_xyz_b, down_quat), dim=-1), 40, gripper_cmd=-1.0, phase_label="close", collision_check=False
    )
    move_cartesian_line(grasp_xyz_b + grasp_xyz_b.new_tensor([[0.0, 0.0, 0.20]]), -1.0, "lift")
    executor.hold_pose(
        tcp_pose_b(env).clone(), 30, gripper_cmd=-1.0, phase_label="lift_settle", collision_check=False
    )

    grasp_check = target_grasp_metrics(env, initial_cube_z_b)
    report["grasp"] = grasp_check
    if not grasp_check["held"]:
        raise RuntimeError(f"Target cube was not physically held after lift: {grasp_check}")

    # --- Stage 4: Attach carried-cube collision sphere and plan transfer over destination tray ---
    tcp_now, cube_now = tcp_pose_b(env), target_cube_pose_b(env)
    grasp_offset_tcp, _ = subtract_frame_transforms(
        tcp_now[:, :3], tcp_now[:, 3:], cube_now[:, :3], cube_now[:, 3:]
    )
    circumscribed_radius = math.sqrt(3.0) * 0.02
    carried_sphere = torch.cat(
        (grasp_offset_tcp.to("cuda:0"), grasp_offset_tcp.new_tensor([[circumscribed_radius]]).to("cuda:0")),
        dim=-1,
    )
    planner.attach_spheres_to_robot(sphere_tensor=carried_sphere, link_name="carried_cube")
    report["planner_cube_sphere_in_tcp"] = carried_sphere[0].cpu().tolist()

    root_pos_w = env.scene["robot"].data.root_pos_w.torch
    tray_xy_w = settings["trays"][env.execute_tray]["center_xy_m"]
    tray_floor_z_w = settings["table_top_z_m"] + settings["tray"]["bottom_thickness_m"]
    desired_cube_b = tcp_now.new_tensor([[*tray_xy_w, tray_floor_z_w + 0.02 + 0.015]]) - root_pos_w
    release_xyz_b = desired_cube_b - quat_apply(down_quat, grasp_offset_tcp)

    pre_place_pose_b = torch.cat(
        (release_xyz_b + release_xyz_b.new_tensor([[0.0, 0.0, 0.18]]), down_quat), dim=-1
    )
    plan_and_execute_joint_trajectory(executor, pre_place_pose_b, "planned_transfer", report)

    # --- Stage 5: Lower into tray, open gripper, retreat, and verify 10-step stability ---
    move_cartesian_line(release_xyz_b, -1.0, "lower_to_tray")
    release_tcp_w = tcp_pose_b(env)[0, :3].clone() + root_pos_w[0]
    env._release_w = release_tcp_w

    executor.hold_pose(
        torch.cat((release_xyz_b, down_quat), dim=-1), 50, gripper_cmd=1.0, phase_label="release", collision_check=False
    )
    planner.detach_spheres_from_robot("carried_cube")

    move_cartesian_line(release_xyz_b + release_xyz_b.new_tensor([[0.0, 0.0, 0.12]]), 1.0, "local_retreat")
    executor.allowed_finger_contact = False

    retreat_pose_b = torch.cat(
        (release_xyz_b + release_xyz_b.new_tensor([[0.0, 0.0, 0.18]]), down_quat), dim=-1
    )
    plan_and_execute_joint_trajectory(executor, retreat_pose_b, "planned_retreat", report)

    stable_count = 0
    stability_history: list[dict[str, Any]] = []
    for _ in range(executor.timing_steps(30)):
        executor.hold_pose(retreat_pose_b, 1, gripper_cmd=1.0, phase_label="verify_stability")
        metrics = placement_metrics(env, settings, release_tcp_w)
        stable_count = stable_count + 1 if metrics["instantaneous_success"] else 0
        stability_history.append(metrics)

    is_success = stable_count >= settings["success"]["stable_steps"]
    report.update(
        success=is_success,
        stable_steps=stable_count,
        release_tcp_w=release_tcp_w.cpu().tolist(),
        final_metrics=stability_history[-1],
        stability_checks=stability_history,
        steps=len(executor.actions),
        simulated_s=len(executor.actions) * env.step_dt,
        max_joint_tracking_error_rad=max(
            r.get("joint_tracking_error_rad", 0.0) for r in executor.traces
        ),
        max_arm_contact_N=max(r["arm_contact_force_N"] for r in executor.traces),
        max_forbidden_hand_contact_N=max(
            r["forbidden_hand_contact_force_N"] for r in executor.traces
        ),
        max_finger_world_contact_N=executor.max_finger_world_force,
        minimum_hand_table_clearance_m=min(
            r["gripper_mesh_aabb_table_clearance_m"] for r in executor.traces
        ),
        non_target_motion=track_non_targets(env),
        instruction=env.instruction,
        executed_target={"color": env.execute_color, "tray": env.execute_tray},
    )
    if not is_success:
        raise RuntimeError(f"Scripted placement failed final stability criterion: {stability_history[-1]}")
