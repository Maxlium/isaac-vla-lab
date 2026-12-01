"""Task-agnostic synchronized HDF5 trajectory recorder for dual-camera VLA episodes.

Recording Timeline & Pairing Contract:
    Episode Start (settled) -> recorder.observe()         [writes o[0]]
    Step t = 0 .. T-1:
        recorder.before(phase) -> save keyframe PNG on phase change
        env.step(a[t])         -> advance 10 physics substeps (0.1 s) & render cameras
        recorder.after(a[t])   -> append a[t], tcp_ref[t], phase[t], then observe() [writes o[t+1]]
    Episode End             -> recorder.finish(success)   [T actions paired with T+1 observations]

Task Extensibility:
    Pass ``task`` (implementing ``get_recorder_attributes`` and ``collect_auxiliary_observations``)
    so any new manipulation scene can log custom object ground-truth fields into ``auxiliary/``
    while keeping ``observations/*`` and ``actions`` 100% standardized for LeRobot & SmolVLA.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import h5py
import numpy as np
from PIL import Image
import torch

from ..utils.io import sha256_file
from .cameras import capture_camera_rgb, verify_wrist_camera_mount
from .robot import ARM_JOINTS, measurable_robot_state, tcp_pose_b


class EpisodeRecorder:
    """Synchronized dual-camera, robot-state, and joint-action HDF5 episode recorder.

    When ``dataset_path=None`` (used during replay and closed-loop policy evaluation),
    full HDF5 disk writes are skipped while strict physics-step alignment, camera frame-drop
    checks, wrist-mount verification, and keyframe PNG captures remain active.
    """

    def __init__(
        self,
        env: Any,
        keyframe_dir: Path,
        dataset_path: Path | None = None,
        task: Any | None = None,
    ) -> None:
        """Initialize the recorder at the start of a settled episode.

        Args:
            env: Active single-environment Isaac Lab instance.
            keyframe_dir: Directory where phase-transition and initial/final PNG frames
                are written (e.g., ``runtime_dir / "keyframes"``).
            dataset_path: Optional path for creating a new ``.hdf5`` file (opened in
                exclusive ``"x"`` mode so existing recordings are never overwritten).
                Pass ``None`` for summary-only synchronization verification.
            task: Optional ``BaseTask`` plugin providing task-specific HDF5 header
                attributes and ``auxiliary/*`` ground-truth observations.
        """
        self.env = env
        self.keyframe_dir = keyframe_dir
        self.dataset_path = dataset_path
        self.task = task

        self.keyframe_dir.mkdir(parents=True, exist_ok=True)
        self.file: h5py.File | None = h5py.File(dataset_path, "x") if dataset_path else None

        self.count: int = 0
        self.observations: list[dict[str, int]] = []
        self.previous_label: str | None = None
        self.latest_images: dict[str, np.ndarray] = {}

        self.start_step: int = env.sim.get_physics_step_count()
        self.started_monotonic: float = time.monotonic()
        self.max_camera_position_error: float = 0.0
        self.max_camera_rotation_error: float = 0.0

        # --- Write standardized VLA data-contract attributes to HDF5 header ---
        if self.file is not None:
            self.file.attrs["dataset_schema_version"] = 1
            self.file.attrs["observation_pairing"] = (
                "observations[t], actions[t], observations[t+1]; T actions, T+1 observations"
            )
            self.file.attrs["action_layout"] = json.dumps(
                ARM_JOINTS + ["gripper_binary_open_1_close_minus1"]
            )
            self.file.attrs["robot_state_layout"] = json.dumps(ARM_JOINTS + ["finger_joint"])
            self.file.attrs["control_dt_s"] = env.step_dt
            self.file.attrs["quaternion_order"] = "xyzw"
            self.file.attrs["expert_uses_object_truth"] = True
            self.file.attrs["language"] = getattr(env, "language", "")
            self.file.attrs["policy_inputs"] = (
                "RGB camera(s), observations/robot_state, language; auxiliary is excluded"
            )
            self.file.attrs["camera_order"] = json.dumps(["front", "wrist"])

            if hasattr(env, "instruction"):
                self.file.attrs["instruction"] = json.dumps(env.instruction)
            if "layout" in getattr(env, "settings", {}):
                self.file.attrs["layout"] = json.dumps(env.settings["layout"])
            if self.task is not None:
                for attr_key, attr_val in self.task.get_recorder_attributes(env).items():
                    self.file.attrs[attr_key] = attr_val

    def append(self, dataset_name: str, sample: Any) -> None:
        """Append a single timestep sample along extensible axis 0 of an HDF5 dataset.

        RGB streams are chunked frame-by-frame with fast ``gzip`` level-1 compression so
        full episodes stream directly to disk without accumulating gigabytes in RAM.

        Args:
            dataset_name: Slash-separated HDF5 path (e.g., ``"observations/rgb_front"``
                or ``"actions"``).
            sample: Array-like or scalar sample for the current timestep.
        """
        if self.file is None:
            return

        array = np.asarray(sample)
        if dataset_name not in self.file:
            create_kwargs: dict[str, Any] = {
                "shape": (0, *array.shape),
                "maxshape": (None, *array.shape),
                "dtype": array.dtype,
            }
            if dataset_name.startswith("observations/rgb"):
                create_kwargs.update(
                    chunks=(1, *array.shape), compression="gzip", compression_opts=1
                )
            self.file.create_dataset(dataset_name, **create_kwargs)

        ds = self.file[dataset_name]
        ds.resize(len(ds) + 1, axis=0)
        ds[-1] = array

    def observe(self) -> None:
        """Capture a synchronized observation across joints, both RGB cameras, and auxiliary state.

        Raises:
            RuntimeError: If wrist camera mounting drifts, physics substeps per action
                deviate from ``env.cfg.decimation``, or either camera drops/duplicates a frame.
        """
        # --- Stage 1: Capture front & wrist RGB sensors and proprioceptive state ---
        front_rgb, front_frame = capture_camera_rgb(self.env, "front_camera")
        wrist_rgb, wrist_frame = capture_camera_rgb(self.env, "wrist_camera")
        self.latest_images = {"front": front_rgb, "wrist": wrist_rgb}

        elapsed_physics_steps = self.env.sim.get_physics_step_count() - self.start_step
        sync_row = {
            "physics_step": elapsed_physics_steps,
            "camera_frame": front_frame,
            "wrist_frame": wrist_frame,
        }

        values: dict[str, Any] = {
            "observations/rgb_front": front_rgb,
            "observations/rgb_wrist": wrist_rgb,
            "observations/robot_state": measurable_robot_state(self.env)[0].cpu().numpy(),
            "observations/time_s": np.float64(elapsed_physics_steps * self.env.cfg.sim.dt),
            "observations/physics_step": np.int64(elapsed_physics_steps),
            "observations/camera_frame_front": np.int64(front_frame),
            "observations/camera_frame_wrist": np.int64(wrist_frame),
            "auxiliary/tcp_pose_b": tcp_pose_b(self.env)[0].cpu().numpy(),
        }

        for cam_prefix in ("front", "wrist"):
            cam = self.env.scene[f"{cam_prefix}_camera"]
            values[f"auxiliary/camera_{cam_prefix}_pose_w_ros"] = (
                torch.cat((cam.data.pos_w.torch[0], cam.data.quat_w_ros.torch[0])).cpu().numpy()
            )

        # Append task-specific ground-truth diagnostics into auxiliary/* (never policy input).
        if self.task is not None:
            values.update(self.task.collect_auxiliary_observations(self.env))

        # --- Stage 2: Verify wrist camera rigid mount calibration ---
        pos_err, rot_err = verify_wrist_camera_mount(self.env, self.env.settings)
        self.max_camera_position_error = max(self.max_camera_position_error, pos_err)
        self.max_camera_rotation_error = max(self.max_camera_rotation_error, rot_err)

        # --- Stage 3: Verify exact physics-step and dual-camera frame lockstep ---
        if self.observations:
            prev = self.observations[-1]
            if elapsed_physics_steps - prev["physics_step"] != self.env.cfg.decimation:
                raise RuntimeError("Observation/action physics-step alignment check failed.")
            if (
                front_frame - prev["camera_frame"] != 1
                or wrist_frame - prev["wrist_frame"] != 1
            ):
                raise RuntimeError("Missing or duplicate RGB camera capture frame detected.")

        self.observations.append(sync_row)
        for key, val in values.items():
            self.append(key, val)

    def save_images(self, stem: str) -> None:
        """Save the latest ``front`` and ``wrist`` RGB images as PNG files for inspection.

        Args:
            stem: Filename prefix (e.g., ``"initial"`` writes ``initial_front.png``
                and ``initial_wrist.png``).
        """
        for cam_name, img in self.latest_images.items():
            Image.fromarray(img).save(self.keyframe_dir / f"{stem}_{cam_name}.png")

    def before(self, phase_label: str) -> None:
        """Hook invoked immediately before stepping an action in the environment.

        Args:
            phase_label: Symbolic motion phase name (e.g., ``"planned_approach"``).
                Whenever the phase changes, a diagnostic keyframe pair is saved.
        """
        if not self.observations:
            self.observe()
        if phase_label != self.previous_label:
            self.save_images(phase_label)
            self.previous_label = phase_label
            print(f"[Motion] {phase_label} (step {self.count})", flush=True)

    def after(
        self,
        action: np.ndarray,
        tcp_reference: np.ndarray,
        phase_label: str,
    ) -> None:
        """Hook invoked immediately after ``env.step(action)`` completes.

        Appends ``action[t]``, ``tcp_reference[t]``, and ``phase[t]``, increments the step
        counter, and captures ``observations[t + 1]``.

        Args:
            action: 1D array of shape ``(7,)`` containing the executed 6 absolute joint
                targets (rad) and binary gripper command (``+1`` open / ``-1`` close).
            tcp_reference: 1D diagnostic array of shape ``(8,)`` containing the ``robot_base``
                TCP reference ``[x, y, z, qx, qy, qz, qw, gripper]``.
            phase_label: Motion stage label encoded into the ``phase`` dataset.
        """
        self.append("actions", np.asarray(action, dtype=np.float32))
        self.append("tcp_reference", np.asarray(tcp_reference, dtype=np.float32))
        self.append("phase", np.asarray(phase_label.encode("utf-8"), dtype="S48"))
        self.count += 1
        self.observe()

    def finish(self, success: bool, *, save_final_images: bool = True) -> dict[str, Any]:
        """Finalize recording, flush and close the HDF5 file, and compute its SHA-256 digest.

        Args:
            success: Whether the episode satisfied all physical task completion criteria.
            save_final_images: Whether to write ``final_front.png`` and ``final_wrist.png``.

        Returns:
            Summary dictionary with action/observation counts, simulated duration, wall-clock
            elapsed time, camera mount errors, and HDF5 file size / SHA-256 hash.
        """
        if save_final_images and self.latest_images:
            self.save_images("final")

        summary: dict[str, Any] = {
            "actions": self.count,
            "observations": len(self.observations),
            "physics_steps_per_action": self.env.cfg.decimation,
            "camera_frame_stride": 1,
            "elapsed_wall_s": time.monotonic() - self.started_monotonic,
            "simulated_s": self.count * self.env.step_dt,
            "max_wrist_mount_position_error_m": self.max_camera_position_error,
            "max_wrist_mount_rotation_error_rad": self.max_camera_rotation_error,
        }

        if self.file is not None and self.dataset_path is not None:
            self.file.attrs["success"] = bool(success)
            self.file.flush()
            self.file.close()
            self.file = None
            summary.update(
                dataset=str(self.dataset_path),
                dataset_bytes=self.dataset_path.stat().st_size,
                dataset_sha256=sha256_file(self.dataset_path),
            )
        return summary
