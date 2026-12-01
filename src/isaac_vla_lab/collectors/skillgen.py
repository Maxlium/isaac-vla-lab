"""Standalone Isaac Lab SkillGen + cuRobo single-episode demonstration collector.

How SkillGen Differs from Scripted and Mimic:
    - Extracts only contact-rich skill segments (e.g., ``descend_grasp..lift_settle`` and
      ``lower_to_tray..release``) from the annotated seed dataset.
    - Invokes :class:`SkillGenCuroboPlanner` at every skill entry to synthesize a collision-free
      10 Hz cuRobo joint trajectory (with carried-object sphere attachment during transfer)
      instead of blind linear SE(3) interpolation.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import torch
from isaaclab.app import launch_simulation
from isaaclab.utils import instantiate
from isaaclab.utils.math import quat_from_matrix

from ..envs.cameras import set_viewport_camera
from ..envs.robot import ARM_JOINTS
from ..planning.curobo_planner import create_curobo_planner, update_curobo_world
from ..planning.urdf_builder import derive_curobo_robot_from_usd
from ..tasks.color_tray_sorting.mimic_adapter import pose_to_matrix
from ..tasks.registry import get_task
from ..utils.io import CUROBO_COMMIT, read_json, sha256_file, verify_source_revision, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime
from .base import (
    SafetyMonitor,
    finalize_recorded_episode,
    prepare_settled_trial,
    run_datagen_event_loop,
)


class SkillGenCuroboPlanner:
    """Adapter implementing Isaac Lab SkillGen's ``motion_planner`` interface via cuRobo."""

    visualize_spheres: bool = False
    step_size: float | None = None

    def __init__(
        self,
        env: Any,
        task: Any,
        planner: Any,
        obstacle_boxes: dict[str, dict[str, Any]],
        settle_steps: int,
        report: dict[str, Any],
    ) -> None:
        """Initialize the SkillGen transition planner adapter.

        Args:
            env: Active ``SortingMimicEnv`` (or task-specific ``ManagerBasedRLMimicEnv``).
            task: Active :class:`BaseTask` plugin providing obstacle refresh & carried-sphere hooks.
            planner: Initialized cuRobo ``MotionGen`` at ``interpolation_dt = env.step_dt`` (0.1 s).
            obstacle_boxes: Mutable ``robot_base`` cuboid obstacle dictionary.
            settle_steps: Number of stationary hold waypoints appended at each planned endpoint.
            report: Mutable episode report updated with ``plans`` entries.
        """
        self.env = env
        self.task = task
        self.planner = planner
        self.obstacle_boxes = obstacle_boxes
        self.settle_steps = settle_steps
        self.report = report
        self.config = SimpleNamespace(motion_noise_scale=0.0)
        self._planned_poses: list[torch.Tensor] = []

    def update_world_and_plan_motion(
        self,
        target_pose: torch.Tensor,
        expected_attached_object: str | None,
        env_id: int,
        **kwargs: Any,
    ) -> bool:
        """Refresh scene obstacles, attach/detach carried sphere, and plan a 10 Hz transition."""
        from curobo.types.math import Pose
        from curobo.types.state import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

        e = self.env
        self.task.refresh_planning_obstacles(e, self.obstacle_boxes)
        update_curobo_world(self.planner, self.obstacle_boxes)

        if expected_attached_object:
            self.task.attach_carried_object_to_planner(e, self.planner)
        else:
            self.planner.detach_spheres_from_robot("carried_cube")

        current_q = e.scene["robot"].data.joint_pos.torch[:, e.arm_ids].to("cuda:0")
        goal_quat_xyzw = quat_from_matrix(target_pose[:3, :3]).to("cuda:0")

        # Reorder xyzw [0,1,2,3] -> cuRobo wxyz [3,0,1,2].
        result = self.planner.plan_single(
            JointState.from_position(current_q, joint_names=ARM_JOINTS),
            Pose(
                target_pose[:3, 3].to("cuda:0").reshape(1, 3),
                goal_quat_xyzw[[3, 0, 1, 2]].reshape(1, 4),
            ),
            MotionGenPlanConfig(
                max_attempts=3,
                enable_graph=True,
                enable_graph_attempt=1,
                time_dilation_factor=0.25,
            ),
        )

        plan_row: dict[str, Any] = {
            "success": bool(result.success.item()),
            "status": str(result.status),
            "attached": expected_attached_object,
        }
        self.report.setdefault("plans", []).append(plan_row)
        if not plan_row["success"]:
            return False

        traj = result.get_interpolated_plan().get_ordered_joint_state(ARM_JOINTS)
        q_seq = traj.position
        if abs(float(result.interpolation_dt) - e.step_dt) > 1e-6:
            raise RuntimeError("SkillGen cuRobo interpolation_dt does not match env.step_dt.")
        if not self.planner.rollout_fn.rollout_constraint(
            q_seq.unsqueeze(1), use_batch_env=False
        ).feasible.all():
            raise RuntimeError("SkillGen planned transition violated c-space constraints.")

        q_seq = torch.cat((q_seq, q_seq[-1:].expand(self.settle_steps, -1)), dim=0)
        fk = self.planner.kinematics.get_state(q_seq)
        poses_4x4 = list(
            pose_to_matrix(
                torch.cat((fk.ee_position, fk.ee_quaternion[:, [1, 2, 3, 0]]), dim=-1)
            ).to(e.device)
        )

        self._planned_poses = poses_4x4
        e.safety_monitor.planned_waypoints = deque(zip(poses_4x4, q_seq))
        plan_row["waypoints"] = len(q_seq)
        return True

    def get_planned_poses(self) -> list[torch.Tensor]:
        """Return ``4x4`` waypoint matrices queued by the latest ``update_world_and_plan_motion`` call."""
        return self._planned_poses


def collect_skillgen_episode(args: Any) -> dict[str, Any]:
    """Collect and verify one demonstration episode using Isaac Lab SkillGen + cuRobo.

    Args:
        args: Parsed CLI ``argparse.Namespace`` containing ``dataset``, ``seed_dataset``,
            ``scene``, ``config`` (``configs/collectors/skillgen.json``), ``case``, ``layout``,
            ``seed``, optional ``red_xy`` / ``layout_json``, ``split``, ``group``,
            ``manifest_sha256``, ``device``, ``view``, and ``report``.

    Returns:
        Completed episode report dictionary.
    """
    if args.split not in ("train", "validation"):
        raise ValueError("Demonstrations may only be collected for 'train' or 'validation' splits.")
    if args.seed_dataset is None or not args.seed_dataset.is_file():
        raise ValueError("SkillGen collection requires an existing --seed-dataset HDF5 file.")
    if args.dataset.exists():
        raise FileExistsError(f"Refusing to overwrite existing demonstration: {args.dataset}")

    scene_cfg = read_json(args.scene)
    collector_cfg = read_json(args.config)
    task = get_task(scene_cfg)

    layout_spec: dict[str, Any] = (
        json.loads(args.layout_json)
        if getattr(args, "layout_json", None)
        else {"layout": args.layout, "seed": args.seed}
    )
    if getattr(args, "red_xy", None) is not None:
        layout_spec["red_xy_m"] = list(args.red_xy)

    settings = task.resolve_episode_settings(scene_cfg, layout_spec)
    instruction = settings["cases"][args.case]
    seed_path = args.seed_dataset.resolve()
    seed_hash = sha256_file(seed_path)

    report: dict[str, Any] = {
        "operation": "episode",
        "method": "skillgen",
        "passed": False,
        "case": args.case,
        "split": args.split,
        "seed": int(layout_spec.get("seed", args.seed)),
        "initial_condition_id": args.group or f"{args.split}-{args.layout}-{args.seed}",
        "config_sha256": sha256_file(args.config),
        "scene_sha256": sha256_file(args.scene),
        "seed_sha256": seed_hash,
    }
    if getattr(args, "manifest_sha256", None):
        report["manifest_sha256"] = args.manifest_sha256

    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    run_parent = args.report.parent if args.report else args.dataset.parent
    run_parent.mkdir(parents=True, exist_ok=True)

    pending_hdf5 = args.dataset.with_name(f".{args.dataset.stem}.{uuid4().hex}.inprogress.hdf5")
    recorder = None

    with tempfile.TemporaryDirectory(prefix="runtime-skillgen-", dir=run_parent) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        configure_omniverse_runtime(runtime_dir)

        env_cfg = task.make_mimic_env_cfg(
            args.device, runtime_dir, settings, collector_cfg, use_skillgen=True
        )

        with launch_simulation(env_cfg, args):
            env = None
            try:
                env_cfg.class_type = task.get_mimic_env_class()
                env = instantiate(env_cfg)
                task.configure_episode(env, settings, instruction, args.view)
                set_viewport_camera(env, settings, args.view)

                report["curobo_commit"] = verify_source_revision("curobo", CUROBO_COMMIT)
                usd_desc, curobo_robot_cfg = derive_curobo_robot_from_usd(env, runtime_dir, report)
                collector_cfg["robot_model"] = curobo_robot_cfg

                env.setup_mimic(collector_cfg)
                obstacle_boxes = task.build_planning_obstacles(env, settings)
                # SkillGen consumes exactly one planned waypoint per 10 Hz environment step.
                planner = create_curobo_planner(
                    curobo_robot_cfg, obstacle_boxes, interpolation_dt_s=env.step_dt
                )

                monitor = SafetyMonitor(
                    env, task, usd_desc["link_geometry"], "skillgen", collector_cfg
                )
                env.safety_monitor = monitor

                connector = SkillGenCuroboPlanner(
                    env,
                    task,
                    planner,
                    obstacle_boxes,
                    settle_steps=int(collector_cfg.get("planner_settle_steps", 15)),
                    report=report,
                )

                def _reset_trial() -> None:
                    nonlocal recorder
                    recorder = prepare_settled_trial(
                        env,
                        task,
                        monitor,
                        int(collector_cfg["preparation_steps"]),
                        runtime_dir,
                        pending_hdf5,
                        report,
                    )

                gen_result = run_datagen_event_loop(
                    env,
                    seed_path,
                    args.case,
                    motion_planner=connector,
                    reset_callback=_reset_trial,
                    report=report,
                )
                if not gen_result.get("success") or recorder is None:
                    raise RuntimeError("Isaac Lab SkillGen generator did not achieve stable placement.")

                finalize_recorded_episode(
                    env,
                    task,
                    monitor,
                    recorder,
                    collector_name="skillgen",
                    execution_controller="official_SkillGen_UR_MotionGen_and_DLS",
                    report=report,
                    extra_hdf5_attrs={"source_seed_sha256": seed_hash},
                )
                recorder = None

                os.link(pending_hdf5, args.dataset)
                report["recording"]["dataset"] = str(args.dataset)
            except Exception as exc:
                report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                try:
                    if recorder is not None:
                        if recorder.observations:
                            report["failed_recording"] = recorder.finish(False)
                        elif recorder.file is not None:
                            recorder.file.close()
                    if env is not None:
                        env.close()
                finally:
                    pending_hdf5.unlink(missing_ok=True)
                    if args.report:
                        write_json_atomic(args.report, report)
                    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                    shutil.rmtree(runtime_dir, ignore_errors=True)

    return report
