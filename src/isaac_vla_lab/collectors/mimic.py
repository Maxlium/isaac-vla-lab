"""Standalone Isaac Lab Mimic single-episode demonstration collector.

How Mimic Differs from Scripted and SkillGen:
    - Consumes an annotated seed HDF5 file (--seed-dataset) created from >= 1 scripted demo.
    - Transforms object-centric subtask trajectories to the new episode's object poses and
      bridges subtask boundaries via linear SE(3) waypoint interpolation + local DLS IK
      (no cuRobo global trajectory optimization during online execution).
    - Enforces the exact same SafetyMonitor and 10-step placement stability check as Scripted.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from uuid import uuid4

from isaaclab.app import launch_simulation
from isaaclab.utils import instantiate

from ..envs.cameras import set_viewport_camera
from ..planning.urdf_builder import derive_curobo_robot_from_usd
from ..tasks.registry import get_task
from ..utils.io import CUROBO_COMMIT, read_json, sha256_file, verify_source_revision, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime
from .base import (
    SafetyMonitor,
    finalize_recorded_episode,
    prepare_settled_trial,
    run_datagen_event_loop,
)


def collect_mimic_episode(args: Any) -> dict[str, Any]:
    """Collect and verify one demonstration episode using Isaac Lab Mimic.

    Args:
        args: Parsed CLI ``argparse.Namespace`` containing ``dataset``, ``seed_dataset``,
            ``scene``, ``config`` (``configs/collectors/mimic.json``), ``case``, ``layout``,
            ``seed``, optional ``red_xy`` / ``layout_json`` / ``source_offset``, ``split``,
            ``group``, ``manifest_sha256``, ``device``, ``view``, and ``report``.

    Returns:
        Completed episode report dictionary.
    """
    if args.split not in ("train", "validation"):
        raise ValueError("Demonstrations may only be collected for 'train' or 'validation' splits.")
    if args.seed_dataset is None or not args.seed_dataset.is_file():
        raise ValueError("Mimic collection requires an existing --seed-dataset HDF5 file.")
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
        "method": "mimic",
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

    with tempfile.TemporaryDirectory(prefix="runtime-mimic-", dir=run_parent) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        configure_omniverse_runtime(runtime_dir)

        env_cfg = task.make_mimic_env_cfg(
            args.device, runtime_dir, settings, collector_cfg, use_skillgen=False
        )
        if getattr(args, "source_offset", 0):
            offset = int(args.source_offset)
            env_cfg.subtask_configs[collector_cfg["eef_name"]][
                0
            ].first_subtask_start_offset_range = (offset, offset)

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
                monitor = SafetyMonitor(
                    env, task, usd_desc["link_geometry"], "mimic", collector_cfg
                )
                env.safety_monitor = monitor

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
                    env, seed_path, args.case, motion_planner=None, reset_callback=_reset_trial, report=report
                )
                if not gen_result.get("success") or recorder is None:
                    raise RuntimeError("Isaac Lab Mimic generator did not achieve stable placement.")

                finalize_recorded_episode(
                    env,
                    task,
                    monitor,
                    recorder,
                    collector_name="mimic",
                    execution_controller="official_Mimic_waypoints_to_DLS",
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
