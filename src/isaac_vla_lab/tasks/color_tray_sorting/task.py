"""Registered :class:`BaseTask` plugin for colored-cube tray sorting.

Environment Boundary Design:
    Pure NumPy layout & grammar methods (``parse_instruction``, ``build_manifest``,
    ``resolve_episode_settings``) run in both ``.venv`` (manifest generation, LeRobot conversion,
    policy server) and ``$ISAAC_PYTHON``. Isaac Lab simulation modules (``scene``,
    ``scripted_expert``, ``mimic_adapter``) are imported lazily inside simulation methods so
    learning-side tools never require ``isaaclab`` to be installed.
"""

from __future__ import annotations

from collections.abc import Iterable
import json
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from ..base import BaseTask
from ..registry import register_task
from .layouts import (
    CUBE_NAMES,
    build_color_permutation_manifest,
    build_stratified_red_grid_manifest,
    parse_sorting_instruction,
    resolve_sorting_layout,
)


@register_task("language_color_tray_sort", "color_tray_sorting")
class ColorTraySortingTask(BaseTask):
    """UR5e + Robotiq 2F-85 language-conditioned colored-cube tray sorting task."""

    task_id: str = "language_color_tray_sort"

    # --- Pure NumPy / JSON methods (usable in both .venv and ISAAC_PYTHON) ---

    def parse_instruction(self, instruction: str) -> dict[str, str]:
        """Parse ``'Put the {color} cube into the {tray} tray.'`` into ``color`` and ``tray``."""
        return parse_sorting_instruction(instruction)

    def build_manifest(
        self,
        scene_cfg: dict[str, Any],
        task_cfg: dict[str, Any],
        split_counts: dict[str, int],
        seed: int,
        excluded_groups: Iterable[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """Dispatch to stratified red grid or 6-way color permutation manifest builder."""
        strategy = task_cfg.get("layout_strategy", "color_permutations")
        instructions = list(task_cfg.get("instructions") or scene_cfg["cases"].keys())

        if strategy == "stratified_red_grid":
            grid_side = int(task_cfg.get("grid_side", 15))
            return build_stratified_red_grid_manifest(
                scene_cfg, instructions, split_counts, seed, grid_side, excluded_groups
            )
        if strategy == "color_permutations":
            min_sep = float(task_cfg.get("minimum_separation_m", 0.05))
            return build_color_permutation_manifest(
                scene_cfg, instructions, split_counts, seed, min_sep, excluded_groups
            )
        raise ValueError(f"Unknown color_tray_sorting layout_strategy: {strategy!r}")

    def resolve_episode_settings(
        self,
        scene_cfg: dict[str, Any],
        layout_spec: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve cube coordinates and verify footprint clearances."""
        return resolve_sorting_layout(scene_cfg, layout_spec)

    # --- Simulation-side methods (invoked inside $ISAAC_PYTHON) ---

    def make_env_cfg(
        self,
        device: str,
        runtime_dir: Path,
        settings: dict[str, Any],
    ) -> Any:
        """Create standard ``SortingEnvCfg``."""
        from .scene import make_sorting_env_cfg

        return make_sorting_env_cfg(device, runtime_dir, settings)

    def make_mimic_env_cfg(
        self,
        device: str,
        runtime_dir: Path,
        settings: dict[str, Any],
        collector_cfg: dict[str, Any],
        use_skillgen: bool = False,
    ) -> Any:
        """Create ``SortingMimicCfg`` for Isaac Lab Mimic or SkillGen."""
        from .mimic_adapter import make_sorting_mimic_env_cfg

        return make_sorting_mimic_env_cfg(
            device, runtime_dir, settings, collector_cfg, use_skillgen=use_skillgen
        )

    def get_mimic_env_class(self) -> type:
        """Return lazy-loaded ``SortingMimicEnv`` class after Kit startup."""
        from .mimic_adapter import get_sorting_mimic_env_class

        return get_sorting_mimic_env_class()

    def configure_episode(
        self,
        env: Any,
        settings: dict[str, Any],
        instruction: str,
        view: str = "front",
    ) -> None:
        """Bind sorting instruction and episode settings to ``env`` and reset simulation."""
        env.settings = settings
        env.language = instruction
        env.instruction = self.parse_instruction(instruction)
        env.execute_color = env.instruction["color"]
        env.execute_tray = env.instruction["tray"]
        env.playback_view = view
        env.non_target_max_displacement = 0.0
        env.non_target_max_rotation = 0.0
        env.reset()

    def apply_frozen_layout(
        self,
        env: Any,
        settings: dict[str, Any],
        preparation_steps: int,
    ) -> dict[str, Any]:
        """Place the 3 cubes at frozen world XY coordinates and run ``preparation_steps`` settle ticks."""
        from ...envs.cameras import calibrate_and_warm_cameras
        from ...envs.robot import measurable_robot_state

        for color, obj_key in CUBE_NAMES.items():
            cube = env.scene[obj_key]
            pose = cube.data.root_pose_w.torch.clone()
            pose[:, :2] = pose.new_tensor(settings["cubes"][color]["xy_m"])
            cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=None)

        env.sim.forward()
        env.scene.update(0.0)
        calibrate_and_warm_cameras(env, settings)

        hold_action = torch.cat(
            (measurable_robot_state(env)[:, :6], torch.ones((1, 1), device=env.device)), dim=-1
        )
        for _ in range(preparation_steps):
            env.step(hold_action)

        measured_xy = {
            color: env.scene[obj_key].data.root_pose_w.torch[0, :2].tolist()
            for color, obj_key in CUBE_NAMES.items()
        }
        if any(
            not np.allclose(xy, settings["cubes"][color]["xy_m"], atol=3e-4, rtol=0.0)
            for color, xy in measured_xy.items()
        ):
            raise ValueError(f"Settled cube XY drifted from frozen layout: {measured_xy}")
        return {"initial_cube_xy_m": measured_xy}

    def snapshot_settled_objects(self, env: Any) -> dict[str, Any]:
        """Store settled world poses of all 3 cubes on ``env`` for disturbance tracking."""
        env.settled_cube_poses = {
            color: env.scene[obj_key].data.root_pose_w.torch[0].clone()
            for color, obj_key in CUBE_NAMES.items()
        }
        env.non_target_max_displacement = 0.0
        env.non_target_max_rotation = 0.0
        return {color: pose.tolist() for color, pose in env.settled_cube_poses.items()}

    def get_recorder_attributes(self, env: Any) -> dict[str, Any]:
        """Export ``cube_order`` HDF5 root attribute."""
        return {"cube_order": json.dumps(list(CUBE_NAMES))}

    def collect_auxiliary_observations(self, env: Any) -> dict[str, np.ndarray]:
        """Collect ground-truth poses and velocities of goal and non-target cubes."""
        from .scene import active_cube_scene_key

        goal_cube = env.scene[active_cube_scene_key(env, use_requested_goal=True)]
        all_poses = np.stack(
            [
                env.scene[name].data.root_pose_w.torch[0].cpu().numpy()
                for name in CUBE_NAMES.values()
            ]
        )
        return {
            "auxiliary/cube_pose_w": goal_cube.data.root_pose_w.torch[0].cpu().numpy(),
            "auxiliary/cube_velocity_w": torch.cat(
                (goal_cube.data.root_lin_vel_w.torch[0], goal_cube.data.root_ang_vel_w.torch[0])
            )
            .cpu()
            .numpy(),
            "auxiliary/all_cube_pose_w": all_poses,
        }

    def build_planning_obstacles(
        self,
        env: Any,
        settings: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Build ``robot_base`` cuboids for table, both trays, and the 2 non-target cubes."""
        from .scene import tray_boxes

        root_pos_w = env.scene["robot"].data.root_pos_w.torch[0].cpu().numpy()
        world: dict[str, dict[str, Any]] = {
            "table": {"dims": [1.6, 1.2, 0.75], "pose": [0.5, 0.0, -0.375, 1.0, 0.0, 0.0, 0.0]}
        }
        for box_name, (dims, center_w) in tray_boxes(settings).items():
            rel_xyz = (np.asarray(center_w) - root_pos_w).tolist()
            world[box_name] = {"dims": dims, "pose": [*rel_xyz, 1.0, 0.0, 0.0, 0.0]}

        for color, obj_key in CUBE_NAMES.items():
            if color == env.execute_color:
                continue
            rel_xyz = (
                env.scene[obj_key].data.root_pos_w.torch[0].cpu().numpy() - root_pos_w
            ).tolist()
            world[f"cube_{color}"] = {
                "dims": [settings["cube_size_m"]] * 3,
                "pose": [*rel_xyz, 1.0, 0.0, 0.0, 0.0],
            }
        return world

    def refresh_planning_obstacles(
        self,
        env: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
    ) -> None:
        """Refresh non-target cube poses inside ``obstacle_boxes``."""
        root_pos_w = env.scene["robot"].data.root_pos_w.torch[0]
        for color, obj_key in CUBE_NAMES.items():
            if color != env.execute_color and f"cube_{color}" in obstacle_boxes:
                rel_xyz = (env.scene[obj_key].data.root_pos_w.torch[0] - root_pos_w).tolist()
                obstacle_boxes[f"cube_{color}"]["pose"][:3] = rel_xyz

    def compute_target_object_tcp_distance(self, env: Any) -> float:
        """Return Euclidean distance (m) between ``execute_color`` cube center and TCP."""
        from ...envs.robot import tcp_pose_b
        from .scene import target_cube_pose_b

        return float((target_cube_pose_b(env)[0, :3] - tcp_pose_b(env)[0, :3]).norm().item())

    def attach_carried_object_to_planner(self, env: Any, planner: Any) -> list[float]:
        """Attach circumscribing collision sphere for the grasped 4 cm cube to ``planner``."""
        from isaaclab.utils.math import subtract_frame_transforms
        from ...envs.robot import tcp_pose_b
        from .scene import target_cube_pose_b

        tcp_now, cube_now = tcp_pose_b(env), target_cube_pose_b(env)
        offset_tcp, _ = subtract_frame_transforms(
            tcp_now[:, :3], tcp_now[:, 3:], cube_now[:, :3], cube_now[:, 3:]
        )
        sphere = torch.cat(
            (offset_tcp, offset_tcp.new_tensor([[math.sqrt(3.0) * 0.02]])), dim=-1
        ).to("cuda:0")
        planner.attach_spheres_to_robot(sphere_tensor=sphere, link_name="carried_cube")
        return sphere[0].cpu().tolist()

    def evaluate_step_safety_and_success(
        self,
        env: Any,
        action_7d: np.ndarray | torch.Tensor,
        release_tcp_w: torch.Tensor | None,
        max_tracking_rad: float,
        allow_target_finger_contact: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate joint tracking, forbidden contact forces, non-target disturbance, and placement."""
        from ...envs.robot import FINGERS, measurable_robot_state, tcp_pose_b
        from .scene import finger_world_contact, placement_metrics, track_non_targets

        measured_state = measurable_robot_state(env)[0]
        if not torch.isfinite(measured_state).all():
            raise RuntimeError("physical_guard: nonfinite measured robot state")

        target_q = measured_state.new_tensor(np.asarray(action_7d)[:6])
        tracking_err = float((measured_state[:6] - target_q).abs().max().item())

        if allow_target_finger_contact is None:
            allow_target_finger_contact = self.compute_target_object_tcp_distance(env) <= 0.065

        hand_sensor = env.scene["hand_contact"]
        hand_forces = hand_sensor.data.net_forces_w_history.torch.norm(dim=-1).amax(dim=(0, 1))
        forbidden_ids = [
            i
            for i, n in enumerate(hand_sensor.body_names)
            if not (allow_target_finger_contact and n in FINGERS)
        ]
        peak_contact_n = max(
            float(hand_forces[forbidden_ids].max().item()),
            float(env.scene["arm_contact"].data.net_forces_w_history.torch.norm(dim=-1).max().item()),
            finger_world_contact(env, allow_target_finger_contact),
        )

        non_target_motion = track_non_targets(env)
        ref_release_w = (
            release_tcp_w
            if release_tcp_w is not None
            else tcp_pose_b(env)[0, :3] + env.scene["robot"].data.root_pos_w.torch[0]
        )
        placement = placement_metrics(env, env.settings, ref_release_w)

        guard_reason: str | None = None
        if tracking_err > max_tracking_rad:
            guard_reason = "joint tracking exceeds limit"
        elif peak_contact_n > env.settings["contact_force_max_N"]:
            guard_reason = "forbidden physical contact"
        elif (
            non_target_motion["max_displacement_m"] > env.settings["non_target_max_displacement_m"]
            or non_target_motion["max_rotation_rad"] > env.settings["non_target_max_rotation_rad"]
        ):
            guard_reason = "non-target object disturbed"

        return {
            "tracking_error_rad": tracking_err,
            "forbidden_contact_N": peak_contact_n,
            "non_target_motion": non_target_motion,
            "placement": placement,
            "guard_reason": guard_reason,
        }

    def run_scripted_expert(
        self,
        env: Any,
        planner: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
        link_geometry: dict[str, Any],
        safety_monitor: Any,
        report: dict[str, Any],
    ) -> None:
        """Instantiate :class:`SortingScriptExecutor` and execute the scripted state machine."""
        from .scripted_expert import SortingScriptExecutor, execute_sorting_scripted_episode

        executor = SortingScriptExecutor(
            env, planner, obstacle_boxes, link_geometry, env.settings, safety_monitor
        )
        execute_sorting_scripted_episode(executor, report)

    def build_seed_episode_payload(
        self,
        hdf5_file: h5py.File,
        fk_model: Any,
        collector_cfg: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate scripted HDF5 demo and build Mimic/SkillGen seed payload."""
        from .mimic_adapter import extract_sorting_seed_data

        return extract_sorting_seed_data(hdf5_file, fk_model, collector_cfg)
