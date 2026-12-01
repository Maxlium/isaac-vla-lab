"""Abstract manipulation task interface for pluggable Isaac Lab VLA scenes.

How to Add a New Scene / Task:
    1. Create a scene config JSON in ``configs/env/<your_scene>.json`` with ``"task": "<your_task_id>"``
       and one or more task variant JSONs in ``configs/tasks/<variant>.json``.
    2. Create ``src/isaac_vla_lab/tasks/<your_task_pkg>/`` subclassing :class:`BaseTask`.
    3. Decorate your subclass with ``@register_task("<your_task_id>")`` and import it in
       ``src/isaac_vla_lab/tasks/__init__.py``.
    4. All top-level stages (manifest, scripted/Mimic/SkillGen collection, replay, LeRobot
       conversion, SmolVLA training, and closed-loop evaluation) will work automatically.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch


class BaseTask(ABC):
    """Contract implemented by every tabletop manipulation scene and task family."""

    task_id: str = "base"

    @abstractmethod
    def parse_instruction(self, instruction: str) -> dict[str, Any]:
        """Validate and parse a natural-language task instruction into semantic goal fields.

        Args:
            instruction: Full English command string (e.g., ``"Put the red cube into the right tray."``).

        Returns:
            Parsed semantic dictionary (e.g., ``{"color": "red", "tray": "right"}``).

        Raises:
            ValueError: If ``instruction`` does not match the task's supported language grammar.
        """

    @abstractmethod
    def build_manifest(
        self,
        scene_cfg: dict[str, Any],
        task_cfg: dict[str, Any],
        split_counts: dict[str, int],
        seed: int,
        excluded_groups: Iterable[dict[str, Any]] = (),
    ) -> dict[str, Any]:
        """Generate disjoint ``train`` / ``validation`` / ``test`` initial object layouts.

        Args:
            scene_cfg: Parsed environment JSON configuration (from ``configs/env/``).
            task_cfg: Parsed task-variant JSON configuration (from ``configs/tasks/``).
            split_counts: Mapping ``{"train": N_tr, "validation": N_val, "test": N_te}``.
            seed: Deterministic integer RNG seed for layout generation.
            excluded_groups: Optional iterable of prior manifest group dicts whose object
                coordinates must not be reused.

        Returns:
            Serializable manifest dictionary containing ``schema_version``, ``instructions``,
            and ``groups`` keyed by layout group ID.
        """

    @abstractmethod
    def resolve_episode_settings(
        self,
        scene_cfg: dict[str, Any],
        layout_spec: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a layout specification to ``scene_cfg`` and verify initial object geometry.

        Args:
            scene_cfg: Base scene configuration dictionary.
            layout_spec: Layout group dictionary (from a manifest or CLI single-episode spec).

        Returns:
            Deep-copied scene settings dictionary with resolved initial object coordinates
            and a ``"layout"`` provenance record.

        Raises:
            ValueError: If any object footprint leaves the workspace or overlaps another object.
        """

    @abstractmethod
    def make_env_cfg(
        self,
        device: str,
        runtime_dir: Path,
        settings: dict[str, Any],
    ) -> Any:
        """Build the standard ``ManagerBasedEnvCfg`` for scripted collection, replay, and eval.

        Args:
            device: Physics simulation device string (typically ``"cpu"``).
            runtime_dir: Temporary runtime directory for simulation logs.
            settings: Resolved episode scene settings dictionary.

        Returns:
            Configured Isaac Lab ``ManagerBasedEnvCfg`` instance.
        """

    @abstractmethod
    def make_mimic_env_cfg(
        self,
        device: str,
        runtime_dir: Path,
        settings: dict[str, Any],
        collector_cfg: dict[str, Any],
        use_skillgen: bool = False,
    ) -> Any:
        """Build the ``ManagerBasedRLMimicEnv`` config for Isaac Lab Mimic or SkillGen.

        Args:
            device: Physics simulation device string (e.g., ``"cpu"``).
            runtime_dir: Temporary runtime directory for simulation logs.
            settings: Resolved episode scene settings dictionary.
            collector_cfg: Mimic or SkillGen collector configuration dictionary.
            use_skillgen: ``True`` for SkillGen skill-boundary mode, ``False`` for Mimic.

        Returns:
            Configured ``MimicEnvCfg`` instance.
        """

    @abstractmethod
    def get_mimic_env_class(self) -> type:
        """Return the ``ManagerBasedRLMimicEnv`` subclass after Omniverse Kit has started."""

    @abstractmethod
    def configure_episode(
        self,
        env: Any,
        settings: dict[str, Any],
        instruction: str,
        view: str = "front",
    ) -> None:
        """Attach episode settings and parsed instruction to ``env`` and trigger ``env.reset()``.

        Args:
            env: Instantiated Isaac Lab environment.
            settings: Resolved episode scene configuration dictionary.
            instruction: English language command for the current episode.
            view: Active GUI camera view name (``"front"``, ``"wrist"``, or ``"none"``).
        """

    @abstractmethod
    def apply_frozen_layout(
        self,
        env: Any,
        settings: dict[str, Any],
        preparation_steps: int,
    ) -> dict[str, Any]:
        """Write frozen test-manifest object coordinates into ``env`` and settle before rollout.

        Args:
            env: Reset Isaac Lab environment.
            settings: Resolved frozen test-case scene settings.
            preparation_steps: Number of open-gripper hold steps to let dynamic objects settle.

        Returns:
            Dictionary of settled initial object coordinates recorded in evaluation reports.
        """

    @abstractmethod
    def snapshot_settled_objects(self, env: Any) -> dict[str, Any]:
        """Record settled initial object poses on ``env`` as the baseline for disturbance checks.

        Args:
            env: Settled Isaac Lab environment immediately prior to ``o[0]``.

        Returns:
            Serializable dictionary mapping object identifiers to their initial world poses.
        """

    def get_recorder_attributes(self, env: Any) -> dict[str, Any]:
        """Return optional task-specific HDF5 root attributes written by ``EpisodeRecorder``."""
        return {}

    @abstractmethod
    def collect_auxiliary_observations(self, env: Any) -> dict[str, np.ndarray]:
        """Collect per-step ground-truth object poses/velocities written to HDF5 ``auxiliary/*``.

        Args:
            env: Active Isaac Lab environment at the current observation tick.

        Returns:
            Mapping from ``"auxiliary/<field>"`` HDF5 dataset paths to NumPy arrays.
        """

    @abstractmethod
    def build_planning_obstacles(
        self,
        env: Any,
        settings: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Construct ``robot_base`` cuboid obstacles (table, receptacles, non-target objects) for cuRobo.

        Args:
            env: Active Isaac Lab environment.
            settings: Episode scene settings dictionary.

        Returns:
            Dictionary of cuRobo cuboid specs ``{"dims": [sx, sy, sz], "pose": [x, y, z, 1, 0, 0, 0]}``.
        """

    @abstractmethod
    def refresh_planning_obstacles(
        self,
        env: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
    ) -> None:
        """Update dynamic non-target object positions inside ``obstacle_boxes`` in place."""

    @abstractmethod
    def compute_target_object_tcp_distance(self, env: Any) -> float:
        """Return Euclidean distance in meters between the active target object and the TCP."""

    @abstractmethod
    def attach_carried_object_to_planner(self, env: Any, planner: Any) -> list[float]:
        """Attach a conservative collision sphere for the grasped target object to ``planner``."""

    @abstractmethod
    def evaluate_step_safety_and_success(
        self,
        env: Any,
        action_7d: np.ndarray | torch.Tensor,
        release_tcp_w: torch.Tensor | None,
        max_tracking_rad: float,
        allow_target_finger_contact: bool | None = None,
    ) -> dict[str, Any]:
        """Evaluate joint tracking, forbidden contacts, non-target motion, and placement success.

        Used identically across Scripted, Mimic, SkillGen, Replay, and Closed-Loop Policy Eval.

        Args:
            env: Active Isaac Lab environment after ``env.step()``.
            action_7d: Executed 7D native action ``[q_0..q_5, gripper_cmd]``.
            release_tcp_w: World XYZ ``(3,)`` tensor where gripper opening began, or ``None``.
            max_tracking_rad: Maximum permissible 6-DoF arm joint tracking error in radians.
            allow_target_finger_contact: Override whether finger-to-target contact is permitted.
                When ``None``, automatically permits contact when TCP is within ``6.5 cm`` of target.

        Returns:
            Dictionary with ``tracking_error_rad``, ``forbidden_contact_N``,
            ``non_target_motion``, ``placement`` (including ``instantaneous_success``),
            and ``guard_reason`` (``None`` if safe, else human-readable violation string).
        """

    @abstractmethod
    def run_scripted_expert(
        self,
        env: Any,
        planner: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
        link_geometry: dict[str, Any],
        safety_monitor: Any,
        report: dict[str, Any],
    ) -> None:
        """Execute a complete scripted demonstration episode on ``env``."""

    @abstractmethod
    def build_seed_episode_payload(
        self,
        hdf5_file: h5py.File,
        fk_model: Any,
        collector_cfg: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Validate a recorded scripted HDF5 episode and extract Isaac Lab Mimic ``EpisodeData`` fields."""
