"""Shared episode safety monitor, trial preparation, and Isaac Lab DataGenerator loop.

Role in Collector Architecture:
    All three collection methods (``scripted``, ``mimic``, ``skillgen``) funnel every
    10 Hz environment step through :class:`SafetyMonitor` and :func:`prepare_settled_trial`
    so physical step budgets, contact limits, table clearances, and ``(o[t], a[t], o[t+1])``
    HDF5 pairing follow one identical, auditable standard.
"""

from __future__ import annotations

import asyncio
from collections import deque
import itertools
import json
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np
import torch
from isaaclab.utils.math import quat_apply, quat_from_matrix

from ..envs.cameras import calibrate_and_warm_cameras
from ..envs.recorder import EpisodeRecorder
from ..envs.robot import measurable_robot_state, tcp_pose_b
from ..envs.state import record_episode_metadata_and_initial_state
from ..planning.urdf_builder import ARM_LINKS


class SafetyMonitor:
    """Per-step physical safety guard, kinematic profiler, and HDF5 recorder bridge."""

    def __init__(
        self,
        env: Any,
        task: Any,
        link_geometry: dict[str, list[dict[str, Any]]],
        method_name: str,
        collector_cfg: dict[str, Any],
    ) -> None:
        """Initialize safety counters and gripper table-clearance check vertices.

        Args:
            env: Active single-environment Isaac Lab instance.
            task: Active :class:`BaseTask` plugin providing contact and placement evaluation.
            link_geometry: USD link collider AABBs from :func:`inspect_usd_robot_geometry`.
            method_name: Collector identifier (``"script"``, ``"mimic"``, or ``"skillgen"``).
            collector_cfg: Collector JSON configuration providing ``maximum_physical_steps``.
        """
        self.env = env
        self.task = task
        self.method_name = method_name
        self.collector_cfg = collector_cfg

        self.recorder: EpisodeRecorder | None = None
        self.phase: str = "prepare"
        self.reference_8d: torch.Tensor | None = None
        self.planned_waypoints: deque[tuple[torch.Tensor, torch.Tensor]] = deque()

        self.physical_steps: int = 0
        self.stable_steps: int = 0
        self.passthrough_steps: int = 0
        self.first_success_physical_step: int | None = None

        self.max_contact_n: float = 0.0
        self.max_tracking_rad: float = 0.0
        self.max_tcp_error_m: float = 0.0
        self.minimum_clearance_m: float = float("inf")

        self.tcp_path_m: float = 0.0
        self.joint_total_variation_rad: float = 0.0
        self.max_joint_speed_rad_s: float = 0.0
        self.max_joint_accel_rad_s2: float = 0.0
        self._last_tcp_b: torch.Tensor | None = None
        self._last_q: torch.Tensor | None = None
        self._last_vel: torch.Tensor | None = None

        self.hand_corners: dict[str, torch.Tensor] = {}
        for link_name, shapes in link_geometry.items():
            if link_name not in ARM_LINKS and link_name != "base_link":
                pts = [
                    pt
                    for shape in shapes
                    for pt in itertools.product(*zip(shape["min"], shape["max"]))
                ]
                if pts:
                    self.hand_corners[link_name] = torch.tensor(
                        pts, dtype=torch.float32, device=env.device
                    )

    def set_step_context(self, phase_label: str, tcp_reference_8d: torch.Tensor) -> None:
        """Register the upcoming motion phase and 8D task-space reference before stepping."""
        self.phase = phase_label
        self.reference_8d = tcp_reference_8d

    def consume_planned_waypoint(
        self,
        target_matrix_4x4: torch.Tensor,
        gripper_cmd: torch.Tensor,
    ) -> torch.Tensor | None:
        """Pop and verify a pre-solved SkillGen cuRobo joint waypoint if one is queued.

        Args:
            target_matrix_4x4: ``(1, 4, 4)`` TCP target matrix passed by ``DataGenerator``.
            gripper_cmd: ``(1, 1)`` binary gripper command ``{-1.0, +1.0}``.

        Returns:
            ``(1, 7)`` native joint action when consuming a planned SkillGen transition,
            or ``None`` when ``DataGenerator`` is executing local subtask waypoints.
        """
        pos, rot = target_matrix_4x4[:, :3, 3], target_matrix_4x4[:, :3, :3]
        self.reference_8d = torch.cat((pos, quat_from_matrix(rot), gripper_cmd), dim=-1)

        if self.planned_waypoints:
            expected_matrix, planned_q = self.planned_waypoints.popleft()
            if not torch.allclose(target_matrix_4x4[0], expected_matrix, atol=1e-5):
                raise RuntimeError("SkillGen planned waypoint order deviated from expected pose.")
            self.phase = "planned_transition"
            self.passthrough_steps += 1
            return torch.cat((planned_q.to(self.env.device).reshape(1, 6), gripper_cmd), dim=-1)

        grasp_done = getattr(self.env, "_signals", {}).get("grasp", False)
        self.phase = f"{self.method_name}_{'place' if grasp_done else 'grasp'}"
        return None

    def before_step(self) -> None:
        """Enforce the maximum episode physical-step budget and notify ``EpisodeRecorder``."""
        if self.physical_steps >= int(self.collector_cfg["maximum_physical_steps"]):
            raise RuntimeError(
                f"Episode exceeded maximum_physical_steps={self.collector_cfg['maximum_physical_steps']}."
            )
        if self.recorder is not None:
            self.recorder.before(self.phase)

    def after_step(self, executed_action_7d: torch.Tensor) -> None:
        """Verify post-step physical safety, update placement stability, and record ``o[t+1]``.

        Args:
            executed_action_7d: Tensor of shape ``(1, 7)`` containing the 6D absolute joint
                targets (rad) and binary gripper command just applied to ``env.step()``.
        """
        e = self.env
        self.physical_steps += 1

        state = measurable_robot_state(e)[0]
        tcp_b = tcp_pose_b(e)[0]
        if not torch.isfinite(state).all() or not torch.isfinite(tcp_b).all():
            raise RuntimeError("Non-finite robot state encountered after physics step.")

        release_w = getattr(e, "_release_w", None)
        step_eval = self.task.evaluate_step_safety_and_success(
            e, executed_action_7d[0].detach().cpu().numpy(), release_w, max_tracking_rad=0.15
        )
        self.max_tracking_rad = max(self.max_tracking_rad, step_eval["tracking_error_rad"])
        self.max_contact_n = max(self.max_contact_n, step_eval["forbidden_contact_N"])

        if step_eval["guard_reason"] is not None:
            raise RuntimeError(f"SafetyMonitor rejected step: {step_eval['guard_reason']}")

        # Check gripper collider clearance above tabletop surface.
        table_z = float(e.settings.get("table_top_z_m", 0.75))
        for link_name, corners in self.hand_corners.items():
            pose_w = e.scene["robot"].data.body_link_pose_w.torch[
                0, e.scene["robot"].body_names.index(link_name)
            ]
            min_z = float(
                (quat_apply(pose_w[3:].expand(len(corners), -1), corners) + pose_w[:3])[:, 2].min()
            )
            clearance = min_z - table_z
            self.minimum_clearance_m = min(self.minimum_clearance_m, clearance)
            if clearance < -0.001:
                raise RuntimeError(f"Gripper geometry crossed tabletop surface ({clearance:.4f} m).")

        # Drop check during Mimic/SkillGen carried transfer prior to release.
        if (
            release_w is None
            and getattr(e, "_signals", {}).get("grasp", False)
            and self.task.compute_target_object_tcp_distance(e) > 0.08
        ):
            raise RuntimeError("Carried target object slipped or dropped during transfer.")

        if self.reference_8d is not None:
            tcp_err = float((tcp_b[:3] - self.reference_8d[0, :3]).norm())
            self.max_tcp_error_m = max(self.max_tcp_error_m, tcp_err)
            if tcp_err > 0.03:
                raise RuntimeError(f"TCP position tracking error exceeded 3 cm ({tcp_err:.4f} m).")

        if release_w is not None:
            if step_eval["placement"]["instantaneous_success"]:
                self.stable_steps += 1
            else:
                self.stable_steps = 0
            if (
                self.stable_steps >= e.settings["success"]["stable_steps"]
                and self.first_success_physical_step is None
            ):
                self.first_success_physical_step = self.physical_steps

        # Append synchronized (a[t], o[t+1]) and accumulate kinematic smoothness metrics.
        if self.recorder is not None:
            ref_row = (
                self.reference_8d[0]
                if self.reference_8d is not None
                else torch.cat((tcp_b, executed_action_7d[0, -1:]))
            )
            self.recorder.after(
                executed_action_7d[0].detach().cpu().numpy(),
                ref_row.detach().cpu().numpy(),
                self.phase,
            )
            if self._last_q is not None and self._last_tcp_b is not None:
                vel = (state[:6] - self._last_q) / e.step_dt
                self.tcp_path_m += float((tcp_b[:3] - self._last_tcp_b).norm())
                self.joint_total_variation_rad += float((state[:6] - self._last_q).abs().sum())
                self.max_joint_speed_rad_s = max(
                    self.max_joint_speed_rad_s, float(vel.abs().max())
                )
                if self._last_vel is not None:
                    accel = (vel - self._last_vel) / e.step_dt
                    self.max_joint_accel_rad_s2 = max(
                        self.max_joint_accel_rad_s2, float(accel.abs().max())
                    )
                self._last_vel = vel.clone()
            self._last_q = state[:6].clone()
            self._last_tcp_b = tcp_b[:3].clone()

    def summary(self) -> dict[str, Any]:
        """Return episode-wide safety, stability, and kinematic smoothness statistics."""
        return {
            "physical_steps": self.physical_steps,
            "stable_steps": self.stable_steps,
            "first_success_physical_step": self.first_success_physical_step,
            "max_forbidden_contact_N": self.max_contact_n,
            "max_joint_tracking_error_rad": self.max_tracking_rad,
            "max_tcp_tracking_error_m": self.max_tcp_error_m,
            "minimum_hand_table_clearance_m": (
                self.minimum_clearance_m if np.isfinite(self.minimum_clearance_m) else None
            ),
            "tcp_path_m": self.tcp_path_m,
            "joint_total_variation_rad": self.joint_total_variation_rad,
            "max_joint_speed_rad_s": self.max_joint_speed_rad_s,
            "max_joint_acceleration_rad_s2": self.max_joint_accel_rad_s2,
            "planner_joint_passthrough_steps": self.passthrough_steps,
        }


def prepare_settled_trial(
    env: Any,
    task: Any,
    monitor: SafetyMonitor,
    preparation_steps: int,
    runtime_dir: Path,
    pending_hdf5_path: Path,
    report: dict[str, Any],
) -> EpisodeRecorder:
    """Reset the environment, settle dynamic objects, and initialize ``EpisodeRecorder`` at ``o[0]``.

    Args:
        env: Active Isaac Lab environment.
        task: Active :class:`BaseTask` plugin.
        monitor: :class:`SafetyMonitor` bound to ``env``.
        preparation_steps: Number of open-gripper hold steps executed prior to recording ``o[0]``.
        runtime_dir: Temporary directory for diagnostic keyframes.
        pending_hdf5_path: Temporary ``.inprogress.hdf5`` path opened exclusively.
        report: Mutable episode report populated with settled initial joint and object states.

    Returns:
        Initialized :class:`EpisodeRecorder` with ``initial_state`` and ``o[0]`` written.
    """
    monitor.recorder = None
    env.reset()
    if hasattr(env, "setup_mimic") and hasattr(env, "mimic_config"):
        env.setup_mimic(env.mimic_config)
    env._release_w = None

    calibrate_and_warm_cameras(env, env.settings)

    hold_open = torch.cat(
        (measurable_robot_state(env)[:, :6], torch.ones((1, 1), device=env.device)), dim=-1
    )
    for _ in range(preparation_steps):
        env.step(hold_open)

    settled_objects = task.snapshot_settled_objects(env)
    recorder = EpisodeRecorder(env, runtime_dir / "keyframes", pending_hdf5_path, task=task)
    record_episode_metadata_and_initial_state(recorder, env, env.settings)
    recorder.observe()

    monitor.recorder = recorder
    monitor.phase = f"{monitor.method_name}_start"
    report["initial_robot_state"] = measurable_robot_state(env)[0].tolist()
    report["initial_object_poses"] = settled_objects
    return recorder


def finalize_recorded_episode(
    env: Any,
    task: Any,
    monitor: SafetyMonitor,
    recorder: EpisodeRecorder,
    collector_name: str,
    execution_controller: str,
    report: dict[str, Any],
    extra_hdf5_attrs: dict[str, Any] | None = None,
) -> None:
    """Verify continuous placement stability, write provenance attributes, and close the HDF5 file."""
    required_stable = int(env.settings["success"]["stable_steps"])
    if monitor.stable_steps < required_stable or getattr(env, "_release_w", None) is None:
        raise RuntimeError(
            f"Episode ended with {monitor.stable_steps}/{required_stable} consecutive stable steps."
        )

    assert recorder.file is not None
    recorder.file.attrs["release_tcp_w"] = env._release_w.cpu().numpy()
    recorder.file.attrs["generation_method"] = collector_name
    recorder.file.attrs["initial_condition_id"] = report["initial_condition_id"]
    recorder.file.attrs["split"] = report["split"]
    recorder.file.attrs["execution_controller"] = execution_controller
    recorder.file.attrs["generation_config_sha256"] = report["config_sha256"]
    if "manifest_sha256" in report:
        recorder.file.attrs["manifest_sha256"] = report["manifest_sha256"]
    if extra_hdf5_attrs:
        for key, value in extra_hdf5_attrs.items():
            recorder.file.attrs[key] = value

    final_eval = task.evaluate_step_safety_and_success(
        env, np.zeros(7, dtype=np.float32), env._release_w, max_tracking_rad=10.0
    )
    recording_summary = recorder.finish(True)
    report.update(
        passed=True,
        success=True,
        steps=recording_summary["actions"],
        release_tcp_w=env._release_w.tolist(),
        final_metrics=final_eval["placement"],
        non_target_motion=final_eval["non_target_motion"],
        recording=recording_summary,
        shared_metrics=monitor.summary(),
    )


def run_datagen_event_loop(
    env: Any,
    seed_dataset_path: Path,
    case_name: str,
    motion_planner: Any | None,
    reset_callback: Callable[[], None],
    report: dict[str, Any],
) -> dict[str, Any]:
    """Drive Isaac Lab ``DataGenerator`` cooperatively alongside Omniverse Kit's asyncio loop.

    Omniverse Kit owns the process event loop, so physics ``env.step()`` calls must execute
    outside ``loop.run_until_complete()`` while the generator coroutine posts reset and
    action requests onto async queues.

    Args:
        env: Instantiated ``ManagerBasedRLMimicEnv`` with ``env.safety_monitor`` attached.
        seed_dataset_path: Annotated seed HDF5 file created by ``seed_annotator.py``.
        case_name: Instruction short key (e.g., ``"red-right"``) used to filter matching seeds.
        motion_planner: ``None`` for Mimic, or a ``SkillGenCuroboPlanner`` adapter for SkillGen.
        reset_callback: Zero-argument callback preparing a settled trial when requested.
        report: Mutable episode report updated with ``generator`` and ``source_demo_keys``.

    Returns:
        Dictionary ``{"success": True}`` upon reaching ``stable_steps`` valid placement ticks.
    """
    from isaaclab.managers import TerminationTermCfg
    from isaaclab_mimic.datagen.data_generator import DataGenerator

    matching_keys: list[str] = []
    with h5py.File(seed_dataset_path, "r") as seed_file:
        for demo_key, demo_grp in seed_file["data"].items():
            prov = json.loads(demo_grp.attrs["provenance"])
            if prov["case"] == case_name:
                if not np.isclose(prov["settings"]["control_dt_s"], env.step_dt):
                    raise ValueError("Seed control_dt_s does not match active scene control_dt_s.")
                matching_keys.append(demo_key)

    if not matching_keys:
        raise ValueError(
            f"Seed dataset {seed_dataset_path} contains no annotated demos for case '{case_name}'."
        )

    generator = DataGenerator(env, dataset_path=str(seed_dataset_path), demo_keys=matching_keys)
    report["generator"] = "isaaclab_mimic.datagen.data_generator.DataGenerator.generate"
    report["source_demo_keys"] = matching_keys

    required_stable = env.settings["success"]["stable_steps"]
    success_term = TerminationTermCfg(
        func=lambda e: torch.tensor(
            [e.safety_monitor.stable_steps >= required_stable], device=e.device
        )
    )

    loop = asyncio.get_event_loop()
    reset_queue: asyncio.Queue[Any] = asyncio.Queue()
    action_queue: asyncio.Queue[Any] = asyncio.Queue()
    gen_task = loop.create_task(
        generator.generate(
            0,
            success_term,
            env_reset_queue=reset_queue,
            env_action_queue=action_queue,
            export_demo=False,
            motion_planner=motion_planner,
        )
    )

    try:
        while not gen_task.done():
            loop.run_until_complete(asyncio.sleep(0))
            while not reset_queue.empty():
                reset_queue.get_nowait()
                reset_callback()
                reset_queue.task_done()
            if not action_queue.empty():
                env_id, act = action_queue.get_nowait()
                if env_id != 0:
                    raise ValueError("Single-environment worker expected env_id == 0.")
                env.step(act.unsqueeze(0))
                action_queue.task_done()
                if env.safety_monitor.stable_steps >= required_stable:
                    return {"success": True}
        return gen_task.result()
    finally:
        if not gen_task.done():
            gen_task.cancel()
            loop.run_until_complete(asyncio.gather(gen_task, return_exceptions=True))
