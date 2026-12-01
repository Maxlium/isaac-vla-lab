"""Standalone Script + cuRobo single-episode demonstration collector.

Pipeline Flow:
    1. Parse scene & task layout -> resolve_episode_settings()
    2. Launch clean ManagerBasedEnv (no MimicEnv wrapper required)
    3. Inspect live USD robot -> derive URDF + swept gripper spheres -> create cuRobo MotionGen
    4. Settle scene for preparation_steps (20 ticks) -> record initial_state & o[0]
    5. Run task.run_scripted_expert() -> record synchronized (a[t], o[t+1])
    6. Verify >= 10 stable placement steps -> hard-link publish .hdf5 & write JSON report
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
from ..planning.curobo_planner import create_curobo_planner
from ..planning.urdf_builder import derive_curobo_robot_from_usd
from ..tasks.registry import get_task
from ..utils.io import CUROBO_COMMIT, read_json, sha256_file, verify_source_revision, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime
from .base import SafetyMonitor, finalize_recorded_episode, prepare_settled_trial


def collect_scripted_episode(args: Any) -> dict[str, Any]:
    """Collect and verify one demonstration episode using the scripted expert + cuRobo.

    Args:
        args: Parsed CLI ``argparse.Namespace`` containing:
            - ``dataset`` (Path): Destination ``.hdf5`` output path (must not exist).
            - ``scene`` (Path): Scene JSON config (e.g., ``configs/env/color_tray_sorting.json``).
            - ``config`` (Path): Script collector JSON config (``configs/collectors/script.json``).
            - ``case`` (str): Instruction key in ``scene["cases"]`` (e.g., ``"red-right"``).
            - ``layout`` (str), ``seed`` (int), optional ``red_xy`` / ``layout_json``: Initial layout.
            - ``split`` (``"train"`` or ``"validation"``), ``group``, ``manifest_sha256``.
            - ``device`` (str, e.g., ``"cpu"``), ``view`` (``"front"`` or ``"wrist"``), ``report`` (Path | None).

    Returns:
        Completed episode report dictionary.
    """
    if args.split not in ("train", "validation"):
        raise ValueError("Demonstrations may only be collected for 'train' or 'validation' splits.")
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

    report: dict[str, Any] = {
        "operation": "episode",
        "method": "script",
        "passed": False,
        "case": args.case,
        "split": args.split,
        "seed": int(layout_spec.get("seed", args.seed)),
        "initial_condition_id": args.group or f"{args.split}-{args.layout}-{args.seed}",
        "config_sha256": sha256_file(args.config),
        "scene_sha256": sha256_file(args.scene),
    }
    if getattr(args, "manifest_sha256", None):
        report["manifest_sha256"] = args.manifest_sha256

    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    run_parent = args.report.parent if args.report else args.dataset.parent
    run_parent.mkdir(parents=True, exist_ok=True)

    pending_hdf5 = args.dataset.with_name(f".{args.dataset.stem}.{uuid4().hex}.inprogress.hdf5")
    recorder = None

    with tempfile.TemporaryDirectory(prefix="runtime-script-", dir=run_parent) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        configure_omniverse_runtime(runtime_dir)
        env_cfg = task.make_env_cfg(args.device, runtime_dir, settings)

        with launch_simulation(env_cfg, args):
            env = None
            try:
                env = instantiate(env_cfg)
                task.configure_episode(env, settings, instruction, args.view)
                set_viewport_camera(env, settings, args.view)

                report["curobo_commit"] = verify_source_revision("curobo", CUROBO_COMMIT)
                usd_desc, curobo_robot_cfg = derive_curobo_robot_from_usd(env, runtime_dir, report)

                obstacle_boxes = task.build_planning_obstacles(env, settings)
                interp_dt = float(settings.get("planner_reference_dt_s", env.step_dt))
                planner = create_curobo_planner(curobo_robot_cfg, obstacle_boxes, interp_dt)

                monitor = SafetyMonitor(
                    env, task, usd_desc["link_geometry"], "script", collector_cfg
                )
                recorder = prepare_settled_trial(
                    env,
                    task,
                    monitor,
                    int(collector_cfg["preparation_steps"]),
                    runtime_dir,
                    pending_hdf5,
                    report,
                )

                report["generator"] = f"{type(task).__module__}.{type(task).__name__}.run_scripted_expert"
                expert_module_file = Path(__import__(type(task).__module__, fromlist=["*"]).__file__)
                task.run_scripted_expert(
                    env, planner, obstacle_boxes, usd_desc["link_geometry"], monitor, report
                )

                finalize_recorded_episode(
                    env,
                    task,
                    monitor,
                    recorder,
                    collector_name="script",
                    execution_controller="cuRobo_joint_path_and_local_DLS",
                    report=report,
                    extra_hdf5_attrs={"expert_source_sha256": sha256_file(expert_module_file)},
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
