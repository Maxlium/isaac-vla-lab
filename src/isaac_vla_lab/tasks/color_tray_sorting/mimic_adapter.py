"""Isaac Lab Mimic & SkillGen environment adapter and seed-boundary validator for tray sorting.

Why ``SortingMimicEnv`` Is Lazy-Loaded:
    Importing ``isaaclab.envs.ManagerBasedRLMimicEnv`` before Omniverse Kit initializes pulls
    in ``usd_exchange`` bindings that conflict with Kit's native USD runtime. Therefore,
    ``SortingMimicCfg.class_type`` stores a module:attribute string and :func:`get_sorting_mimic_env_class`
    constructs the class only after ``launch_simulation()`` has started Kit.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import h5py
import numpy as np
import torch
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mimic_env_cfg import MimicEnvCfg, SubTaskConfig
from isaaclab.utils import configclass, math as pose_math

from ...envs.robot import ARM_JOINTS, RobotiqTaskSpaceActionsCfg, tcp_pose_b
from ...envs.state import quaternion_geodesic_angle
from ...planning.curobo_planner import JointFKModel
from .layouts import CUBE_NAMES
from .scene import (
    SortingEnvCfg,
    make_sorting_env_cfg,
    placement_metrics,
    target_cube_pose_b,
    target_grasp_metrics,
)

_CACHED_MIMIC_ENV_CLS: type | None = None


def pose_to_matrix(pose_xyz_xyzw: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Convert ``(..., 7)`` ``[x, y, z, qx, qy, qz, qw]`` poses into ``(..., 4, 4)`` matrices.

    Args:
        pose_xyz_xyzw: Finite tensor or array with trailing dimension ``7`` (meters + unit ``xyzw``).

    Returns:
        Float32 homogeneous transformation tensor of shape ``(..., 4, 4)``.
    """
    tensor = torch.as_tensor(pose_xyz_xyzw, dtype=torch.float32)
    if tensor.shape[-1] != 7 or not torch.isfinite(tensor).all():
        raise ValueError("Expected finite (..., 7) [x, y, z, qx, qy, qz, qw] pose tensor.")
    quat_norm = tensor[..., 3:].norm(dim=-1)
    if (quat_norm - 1.0).abs().max() > 1e-3:
        raise ValueError("Pose quaternion must be unit-normalized.")
    return pose_math.make_pose(tensor[..., :3], pose_math.matrix_from_quat(tensor[..., 3:]))


def build_mimic_subtask_spec(
    collector_cfg: dict[str, Any],
    use_skillgen: bool = False,
) -> MimicEnvCfg:
    """Build Isaac Lab ``MimicEnvCfg`` subtask definitions from a Mimic or SkillGen JSON config.

    Args:
        collector_cfg: Parsed ``configs/collectors/mimic.json`` or ``skillgen.json``.
        use_skillgen: ``True`` enables explicit skill start/end boundaries for SkillGen.

    Returns:
        Populated ``MimicEnvCfg`` holding ``datagen_config`` and ``subtask_configs``.
    """
    interp_steps = int(
        collector_cfg.get(
            "interpolation_steps",
            collector_cfg.get(
                "skillgen_interpolation_steps" if use_skillgen else "mimic_interpolation_steps", 5
            ),
        )
    )
    spec = MimicEnvCfg()
    spec.datagen_config.use_skillgen = use_skillgen
    spec.datagen_config.generation_guarantee = False
    spec.datagen_config.generation_keep_failed = True
    spec.subtask_configs = {
        collector_cfg["eef_name"]: [
            SubTaskConfig(
                object_ref=sub["object_ref"],
                subtask_term_signal=sub["signal"],
                selection_strategy="nearest_neighbor_object",
                selection_strategy_kwargs={"nn_k": 1},
                action_noise=0.0,
                num_interpolation_steps=interp_steps,
                subtask_start_offset_range=(0, 0),
                subtask_term_offset_range=(0, 0),
            )
            for sub in collector_cfg["subtasks"]
        ]
    }
    return spec


@configclass
class SortingMimicCfg(SortingEnvCfg, ManagerBasedRLEnvCfg, MimicEnvCfg):
    """Combined sorting + RL + Mimic configuration consumed by Isaac Lab ``DataGenerator``."""

    class_type: str = (
        "isaac_vla_lab.tasks.color_tray_sorting.mimic_adapter:SortingMimicEnv"
    )
    episode_length_s: float = 45.0
    rewards: object = {}
    terminations: object = {}


def make_sorting_mimic_env_cfg(
    device: str,
    runtime_dir: Any,
    settings: dict[str, Any],
    collector_cfg: dict[str, Any],
    use_skillgen: bool = False,
) -> SortingMimicCfg:
    """Create a ``SortingMimicCfg`` wrapping the sorting tabletop scene for Mimic or SkillGen."""
    base_cfg = make_sorting_env_cfg(device, runtime_dir, settings)
    cfg = SortingMimicCfg()
    for key, val in vars(base_cfg).items():
        if key not in ("class_type", "ui_window_class_type"):
            setattr(cfg, key, copy.deepcopy(val))

    cfg.class_type = "isaac_vla_lab.tasks.color_tray_sorting.mimic_adapter:SortingMimicEnv"
    cfg.ui_window_class_type = None
    cfg.env_name = collector_cfg["env_name"]

    subtask_spec = build_mimic_subtask_spec(collector_cfg, use_skillgen=use_skillgen)
    cfg.datagen_config = subtask_spec.datagen_config
    cfg.subtask_configs = subtask_spec.subtask_configs
    return cfg


def get_sorting_mimic_env_class() -> type:
    """Construct and cache ``SortingMimicEnv`` once Omniverse Kit is active."""
    global _CACHED_MIMIC_ENV_CLS
    if _CACHED_MIMIC_ENV_CLS is not None:
        return _CACHED_MIMIC_ENV_CLS

    from isaaclab.utils import has_kit

    if not has_kit():
        raise RuntimeError("SortingMimicEnv can only be imported after Omniverse Kit startup.")

    from isaaclab.envs import ManagerBasedRLMimicEnv
    from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction

    class SortingMimicEnv(ManagerBasedRLMimicEnv):
        """Isaac Lab ``ManagerBasedRLMimicEnv`` adapter for UR5e colored-cube tray sorting."""

        def setup_mimic(self, collector_cfg: dict[str, Any]) -> None:
            """Initialize cuRobo FK, local DLS IK, and subtask progress trackers."""
            self.mimic_config = collector_cfg
            self.fk = JointFKModel(collector_cfg["robot_model"])
            self.arm_ids = [self.scene["robot"].joint_names.index(j) for j in ARM_JOINTS]
            self.local_ik = DifferentialInverseKinematicsAction(
                RobotiqTaskSpaceActionsCfg().arm, self
            )
            self._grasp_stable = 0
            self._place_stable = 0
            self._signals = {"grasp": False, "place": False}
            self._starts = {"grasp": False, "place": False}
            self._last_gripper = 1.0
            self._release_w: torch.Tensor | None = None
            self._initial_z = float(target_cube_pose_b(self)[0, 2])

        def get_robot_eef_pose(
            self,
            eef_name: str,
            env_ids: int | torch.Tensor | slice | None = None,
        ) -> torch.Tensor:
            """Return ``(N, 4, 4)`` actual TCP pose matrices in ``robot_base`` coordinates."""
            if eef_name != self.mimic_config["eef_name"]:
                raise ValueError(f"Unknown end-effector name: {eef_name}")
            return pose_to_matrix(tcp_pose_b(self))[slice(None) if env_ids is None else env_ids]

        def action_to_target_eef_pose(self, action: torch.Tensor) -> dict[str, torch.Tensor]:
            """Convert ``(N, 7)`` joint actions into ``(N, 4, 4)`` target TCP poses via FK."""
            act = torch.as_tensor(action)
            if (
                act.ndim != 2
                or act.shape[-1] != 7
                or not torch.isin(act[:, -1], act.new_tensor([-1.0, 1.0])).all()
            ):
                raise ValueError("Expected (N, 7) joint targets + binary gripper {-1, +1}.")
            return {
                self.mimic_config["eef_name"]: pose_to_matrix(self.fk(act[:, :6])).to(self.device)
            }

        @staticmethod
        def actions_to_gripper_actions(actions: torch.Tensor) -> dict[str, torch.Tensor]:
            """Slice the trailing ``(..., 1)`` binary gripper command from ``(..., 7)`` actions."""
            return {"gripper": actions[..., -1:]}

        def target_eef_pose_to_action(
            self,
            target_eef_pose_dict: dict[str, torch.Tensor],
            gripper_action_dict: dict[str, Any],
            action_noise_dict: dict[str, float] | None = None,
            env_id: int = 0,
        ) -> torch.Tensor:
            """Convert a ``4x4`` TCP target + gripper command into a 7D joint action."""
            if env_id != 0 or self.num_envs != 1:
                raise ValueError("Mimic generation requires a single-environment worker (env_id=0).")
            if action_noise_dict and any(float(v) != 0.0 for v in action_noise_dict.values()):
                raise ValueError("Mimic action_noise must be 0.0.")

            matrix = target_eef_pose_dict[self.mimic_config["eef_name"]].to(self.device).reshape(1, 4, 4)
            pos, rot = pose_math.unmake_pose(matrix)
            target_7d = torch.cat((pos, pose_math.quat_from_matrix(rot)), dim=-1)
            gripper = torch.as_tensor(
                gripper_action_dict["gripper"], device=self.device
            ).reshape(1, 1)

            if not torch.isfinite(target_7d).all() or not torch.isin(
                gripper, gripper.new_tensor([-1.0, 1.0])
            ).all():
                raise ValueError("Invalid TCP target pose or non-binary gripper command.")

            if hasattr(self, "safety_monitor"):
                passthrough = self.safety_monitor.consume_planned_waypoint(matrix, gripper)
                if passthrough is not None:
                    return passthrough

            self.local_ik.process_actions(target_7d)
            frame_pos, frame_quat = self.local_ik._compute_frame_pose()
            current_q = self.scene["robot"].data.joint_pos.torch[:, self.arm_ids]
            goal_q = self.local_ik._ik_controller.compute(
                frame_pos, frame_quat, self.local_ik._compute_frame_jacobian(), current_q
            )

            max_delta = self.mimic_config["validation"]["ik_joint_delta_max_rad"]
            if not torch.isfinite(goal_q).all() or (goal_q - current_q).abs().max() > max_delta:
                raise RuntimeError("Discontinuous local IK jump; use a SkillGen connecting plan.")
            if (
                (goal_q.cpu() < self.fk.joint_limits_cpu[0]).any()
                or (goal_q.cpu() > self.fk.joint_limits_cpu[1]).any()
            ):
                raise RuntimeError("Local IK target violates URDF joint position limits.")
            return torch.cat((goal_q, gripper), dim=-1)

        def get_object_poses(
            self,
            env_ids: int | torch.Tensor | slice | None = None,
        ) -> dict[str, torch.Tensor]:
            """Return ``robot_base`` ``4x4`` poses of cubes, ``target_cube``, and ``destination_tray``."""
            root_tf = pose_to_matrix(self.scene["robot"].data.root_pose_w.torch)
            root_inv = torch.linalg.inv(root_tf)

            poses = {
                color: root_inv @ pose_to_matrix(self.scene[name].data.root_pose_w.torch)
                for color, name in CUBE_NAMES.items()
            }
            poses["target_cube"] = poses[self.execute_color]

            tray_xy = self.settings["trays"][self.execute_tray]["center_xy_m"]
            tray_floor_z = (
                self.settings["table_top_z_m"] + self.settings["tray"]["bottom_thickness_m"]
            )
            tray_pose_w = root_tf.new_tensor([[*tray_xy, tray_floor_z, 0.0, 0.0, 0.0, 1.0]])
            poses["destination_tray"] = root_inv @ pose_to_matrix(tray_pose_w)

            sel = slice(None) if env_ids is None else env_ids
            return {k: v[sel] for k, v in poses.items()}

        def get_subtask_start_signals(
            self,
            env_ids: int | torch.Tensor | slice | None = None,
        ) -> dict[str, torch.Tensor]:
            """Return boolean ``grasp`` and ``place`` subtask start signals."""
            sel = slice(None) if env_ids is None else env_ids
            return {
                k: torch.tensor([v], device=self.device)[sel] for k, v in self._starts.items()
            }

        def get_subtask_term_signals(
            self,
            env_ids: int | torch.Tensor | slice | None = None,
        ) -> dict[str, torch.Tensor]:
            """Return boolean ``grasp`` and ``place`` subtask termination signals."""
            sel = slice(None) if env_ids is None else env_ids
            return {
                k: torch.tensor([v], device=self.device)[sel] for k, v in self._signals.items()
            }

        def step(self, action: torch.Tensor) -> Any:
            """Advance physics by one 10 Hz step, update subtask signals, and notify ``SafetyMonitor``."""
            if hasattr(self, "safety_monitor"):
                self.safety_monitor.before_step()

            if hasattr(self, "mimic_config"):
                cmd_open = float(action[0, -1])
                if self._last_gripper < 0.0 and cmd_open > 0.0:
                    self._release_w = (
                        tcp_pose_b(self)[0, :3] + self.scene["robot"].data.root_pos_w.torch[0]
                    )
                self._last_gripper = cmd_open

            step_out = super().step(action)

            if hasattr(self, "mimic_config"):
                grasp_info = target_grasp_metrics(self, self._initial_z)
                self._grasp_stable = self._grasp_stable + 1 if grasp_info["held"] else 0

                obj_poses = self.get_object_poses()
                eef_pose = self.get_robot_eef_pose(self.mimic_config["eef_name"])
                cube_dist = (obj_poses["target_cube"][0, :3, 3] - eef_pose[0, :3, 3]).norm()
                self._starts["grasp"] |= bool(cube_dist < 0.20)
                self._signals["grasp"] |= self._grasp_stable >= max(1, round(1.0 / self.step_dt))

                tray_xy_dist = (obj_poses["destination_tray"][0, :2, 3] - eef_pose[0, :2, 3]).norm()
                self._starts["place"] |= self._signals["grasp"] and bool(tray_xy_dist < 0.03)

                if self._release_w is not None:
                    placed = placement_metrics(self, self.settings, self._release_w)[
                        "instantaneous_success"
                    ]
                    self._place_stable = self._place_stable + 1 if placed else 0
                    self._signals["place"] |= (
                        self._place_stable >= self.settings["success"]["stable_steps"]
                    )

            if hasattr(self, "safety_monitor"):
                self.safety_monitor.after_step(action)
            return step_out

        def get_expected_attached_object(
            self,
            eef_name: str,
            subtask_index: int,
            env_cfg: Any,
        ) -> str | None:
            """Report carried object for SkillGen inter-skill collision planning."""
            if hasattr(self, "safety_monitor"):
                self.safety_monitor.phase = (
                    "skill_grasp" if subtask_index == 0 else "skill_place"
                )
            if subtask_index == 0:
                return None
            if not target_grasp_metrics(self, self._initial_z)["held"]:
                raise RuntimeError("Target cube is not physically held prior to SkillGen transfer.")
            return CUBE_NAMES[self.execute_color]

    _CACHED_MIMIC_ENV_CLS = SortingMimicEnv
    return SortingMimicEnv


def __getattr__(name: str) -> Any:
    """Support Isaac Lab string resolution ``...:SortingMimicEnv`` after Kit starts."""
    if name == "SortingMimicEnv":
        cls = get_sorting_mimic_env_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)


def extract_sorting_seed_data(
    hdf5_file: h5py.File,
    fk_model: JointFKModel,
    collector_cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a recorded scripted sorting HDF5 episode and build its Mimic ``EpisodeData`` dict."""
    if not hdf5_file.attrs["success"] or hdf5_file["actions"].shape[1:] != (7,):
        raise ValueError("Source seed must be a successful 7D joint-position demonstration.")

    settings = json.loads(hdf5_file.attrs["task_settings"])
    instruction = json.loads(hdf5_file.attrs["instruction"])
    actions = torch.from_numpy(hdf5_file["actions"][:])
    actual_tcp = torch.from_numpy(hdf5_file["auxiliary/tcp_pose_b"][:])
    target_tcp = fk_model(actions[:, :6])
    measured_fk = fk_model(hdf5_file["observations/robot_state"][:, :6])

    pos_err = float((measured_fk[:, :3] - actual_tcp[:, :3]).norm(dim=-1).max())
    rot_err = float(quaternion_geodesic_angle(measured_fk[:, 3:], actual_tcp[:, 3:]).max())
    if (
        pos_err > collector_cfg["validation"]["fk_position_max_m"]
        or rot_err > collector_cfg["validation"]["fk_rotation_max_rad"]
    ):
        raise ValueError("Recorded auxiliary TCP pose disagrees with derived cuRobo FK model.")

    phase_labels = [p.decode("utf-8") for p in hdf5_file["phase"][:]]
    total_steps = len(actions)
    starts = [phase_labels.index(sub["start_phase"]) for sub in collector_cfg["subtasks"]]
    grasp_end = phase_labels.index(collector_cfg["subtasks"][0]["end_phase"])

    cube_w = torch.from_numpy(hdf5_file["auxiliary/cube_pose_w"][:])
    root_w = torch.from_numpy(hdf5_file["initial_state/articulation/robot/root_pose"][:])
    base_tf = pose_to_matrix(root_w)
    cube_b = torch.linalg.inv(base_tf) @ pose_to_matrix(cube_w)
    grasp_sep = float((cube_b[grasp_end, :3, 3] - actual_tcp[grasp_end, :3]).norm().item())

    if cube_w[grasp_end, 2] - cube_w[0, 2] < 0.12 or grasp_sep > 0.06:
        raise ValueError("Grasp subtask boundary lacks physical lift/hold evidence.")

    final_jaw = float(hdf5_file["observations/robot_state"][-1, -1])
    final_speed = float(np.linalg.norm(hdf5_file["auxiliary/cube_velocity_w"][-1, :3]))
    if abs(final_jaw) > 0.03 or final_speed > 0.05:
        raise ValueError("Final seed state is not released and stationary.")

    if actual_tcp.shape[0] != total_steps + 1 or not torch.isin(
        actions[:, -1], torch.tensor([-1.0, 1.0])
    ).all():
        raise ValueError("Source observation/action pairing or binary gripper values are invalid.")
    if not np.allclose(
        np.diff(hdf5_file["observations/time_s"][:]), collector_cfg["control_dt_s"], atol=1e-8
    ):
        raise ValueError("Source control timestep differs from collector control_dt_s.")

    cube_order = json.loads(hdf5_file.attrs["cube_order"])
    object_poses = {
        color: torch.linalg.inv(base_tf)
        @ pose_to_matrix(hdf5_file["auxiliary/all_cube_pose_w"][:-1, idx])
        for idx, color in enumerate(cube_order)
    }
    object_poses["target_cube"] = object_poses[instruction["color"]]

    tray_xy = settings["trays"][instruction["tray"]]["center_xy_m"]
    tray_z = settings["table_top_z_m"] + settings["tray"]["bottom_thickness_m"]
    tray_tf = pose_to_matrix(torch.tensor([*tray_xy, tray_z, 0.0, 0.0, 0.0, 1.0]))
    object_poses["destination_tray"] = (
        (torch.linalg.inv(base_tf) @ tray_tf).expand(total_steps, -1, -1).clone()
    )

    start_signals: dict[str, torch.Tensor] = {}
    term_signals: dict[str, torch.Tensor] = {}
    for idx, sub in enumerate(collector_cfg["subtasks"]):
        start_signals[sub["signal"]] = (torch.arange(total_steps) >= starts[idx]).unsqueeze(-1)
        boundary = grasp_end if idx == 0 else total_steps
        term_signals[sub["signal"]] = (torch.arange(total_steps) >= boundary - 1).unsqueeze(-1)

    def _read_hdf5_tree(grp: h5py.Group) -> dict[str, Any]:
        return {
            k: _read_hdf5_tree(v) if isinstance(v, h5py.Group) else torch.from_numpy(v[:])
            for k, v in grp.items()
        }

    eef_name = collector_cfg["eef_name"]
    episode_payload = {
        "actions": actions,
        "initial_state": _read_hdf5_tree(hdf5_file["initial_state"]),
        "obs": {
            "robot_state": torch.from_numpy(hdf5_file["observations/robot_state"][:-1]),
            "datagen_info": {
                "eef_pose": {eef_name: pose_to_matrix(actual_tcp[:-1])},
                "target_eef_pose": {eef_name: pose_to_matrix(target_tcp)},
                "object_pose": object_poses,
                "subtask_start_signals": start_signals,
                "subtask_term_signals": term_signals,
            },
        },
        "auxiliary": {
            "tcp_reference": torch.from_numpy(hdf5_file["tcp_reference"][:]),
            "source_frame_index": torch.arange(total_steps),
            "time_s": torch.from_numpy(hdf5_file["observations/time_s"][:-1]),
        },
        "terminal": {
            "robot_state": torch.from_numpy(hdf5_file["observations/robot_state"][-1:]),
            "tcp_pose_b": actual_tcp[-1:],
            "all_cube_pose_w": torch.from_numpy(hdf5_file["auxiliary/all_cube_pose_w"][-1:]),
        },
    }

    provenance_meta = {
        "language": str(hdf5_file.attrs["language"]),
        "instruction": instruction,
        "layout": settings["layout"],
        "settings": settings,
        "robot_metadata": json.loads(hdf5_file.attrs["robot_metadata"]),
        "release_tcp_w": hdf5_file.attrs["release_tcp_w"].tolist(),
        "actions": total_steps,
        "observations": total_steps + 1,
        "mimic_ranges": [[0, grasp_end], [grasp_end, total_steps]],
        "skillgen_ranges": [[starts[0], grasp_end], [starts[1], total_steps]],
        "fk_position_error_m": pos_err,
        "fk_rotation_error_rad": rot_err,
        "original_reference_max_position_difference_m": float(
            (target_tcp[:, :3] - torch.from_numpy(hdf5_file["tcp_reference"][:, :3]))
            .norm(dim=-1)
            .max()
        ),
    }
    return episode_payload, provenance_meta
