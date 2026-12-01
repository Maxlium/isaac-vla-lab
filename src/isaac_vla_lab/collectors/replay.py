"""Deterministic HDF5 initial-state restoration and joint-action replay verifier.

Replay Verification Flow:
    1. Load saved ``task_settings`` & ``language`` from HDF5 -> instantiate matching BaseTask scene
    2. Verify robot joint order & USD SHA-256 -> restore ``initial_state`` snapshot
    3. Step every recorded 7D joint action ``a[t]`` without invoking cuRobo or the expert
    4. Compare replayed joint states, TCP poses & object positions against recorded ``auxiliary/*``
    5. Assert zero safety violations and >= 10 consecutive steps of valid physical placement
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

import h5py
import numpy as np
import torch
from isaaclab.app import launch_simulation
from isaaclab.utils import instantiate

from ..envs.cameras import calibrate_and_warm_cameras, set_viewport_camera
from ..envs.recorder import EpisodeRecorder
from ..envs.robot import measurable_robot_state, tcp_pose_b
from ..envs.state import (
    read_initial_state_hdf5,
    restore_simulation_state,
    verify_recorded_robot_contract,
)
from ..tasks.registry import get_task
from ..utils.io import PROJECT_ROOT, sha256_file, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime


def replay_recorded_episode(args: Any) -> dict[str, Any]:
    """Replay a recorded native HDF5 episode from its saved physics snapshot and verify fidelity.

    Args:
        args: Parsed CLI ``argparse.Namespace`` containing ``dataset`` (HDF5 path),
            ``device`` (e.g., ``"cpu"``), ``view`` (``"front"`` or ``"wrist"``), and optional ``report``.

    Returns:
        Verification report dictionary including state/TCP/object replay drift and stability counts.
    """
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Demonstration HDF5 file not found: {args.dataset}")

    with h5py.File(args.dataset, "r") as src:
        settings = json.loads(src.attrs["task_settings"])
        instruction = str(src.attrs["language"])

    task = get_task(settings)
    run_parent = args.report.parent if args.report else PROJECT_ROOT / "outputs"
    run_parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"operation": "replay", "passed": False}

    with tempfile.TemporaryDirectory(prefix="runtime-replay-", dir=run_parent) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        configure_omniverse_runtime(runtime_dir)
        env_cfg = task.make_env_cfg(args.device, runtime_dir, settings)

        with launch_simulation(env_cfg, args):
            env = None
            try:
                env = instantiate(env_cfg)
                task.configure_episode(env, settings, instruction, args.view)

                with h5py.File(args.dataset, "r") as file:
                    verify_recorded_robot_contract(file)
                    actions = file["actions"][:]
                    recorded_states = file["observations/robot_state"][:]

                    if (
                        not file.attrs["success"]
                        or actions.ndim != 2
                        or actions.shape[1] != 7
                        or len(actions) == 0
                        or recorded_states.shape != (len(actions) + 1, 7)
                        or not np.isfinite(actions).all()
                        or not np.isin(actions[:, -1], [-1.0, 1.0]).all()
                    ):
                        raise ValueError(
                            "Expected a successful episode with finite 7D absolute joint actions."
                        )

                    restore_simulation_state(
                        env, read_initial_state_hdf5(file["initial_state"], env.device)
                    )
                    calibrate_and_warm_cameras(env, settings)
                    set_viewport_camera(env, settings, args.view)
                    task.snapshot_settled_objects(env)

                    recorder = EpisodeRecorder(env, runtime_dir / "camera", task=task)
                    recorder.observe()

                    release_w = torch.as_tensor(file.attrs["release_tcp_w"], device=env.device)
                    aux = file["auxiliary"]

                    max_state_err = 0.0
                    max_obj_err = 0.0
                    max_tcp_err = 0.0
                    max_contact_n = 0.0
                    max_tracking_rad = 0.0
                    stable_count = 0
                    step_eval: dict[str, Any] = {}

                    for idx, raw_act in enumerate(actions):
                        tick_start = time.monotonic()
                        if not env.sim.is_running():
                            raise RuntimeError("Simulation closed before replay finished.")

                        env.step(torch.as_tensor(raw_act, device=env.device).unsqueeze(0))

                        phase_name = file["phase"][idx].decode("utf-8")
                        allow_finger = phase_name not in (
                            "settle",
                            "planned_approach",
                            "planned_approach_settle",
                        )
                        step_eval = task.evaluate_step_safety_and_success(
                            env,
                            raw_act,
                            release_w,
                            max_tracking_rad=0.15,
                            allow_target_finger_contact=allow_finger,
                        )
                        max_tracking_rad = max(max_tracking_rad, step_eval["tracking_error_rad"])
                        max_contact_n = max(max_contact_n, step_eval["forbidden_contact_N"])
                        if step_eval["guard_reason"] is not None:
                            raise RuntimeError(
                                f"Replay violated physical guard at step {idx}: {step_eval['guard_reason']}"
                            )

                        live_state = measurable_robot_state(env)[0].cpu().numpy()
                        max_state_err = max(
                            max_state_err, float(np.abs(live_state - recorded_states[idx + 1]).max())
                        )

                        live_tcp = tcp_pose_b(env)[0, :3].cpu().numpy()
                        max_tcp_err = max(
                            max_tcp_err,
                            float(np.linalg.norm(live_tcp - aux["tcp_pose_b"][idx + 1, :3])),
                        )

                        live_aux = task.collect_auxiliary_observations(env)
                        if "auxiliary/all_cube_pose_w" in live_aux and "all_cube_pose_w" in aux:
                            obj_diff = np.linalg.norm(
                                live_aux["auxiliary/all_cube_pose_w"][:, :3]
                                - aux["all_cube_pose_w"][idx + 1, :, :3],
                                axis=-1,
                            )
                            max_obj_err = max(max_obj_err, float(obj_diff.max()))

                        recorder.count += 1
                        recorder.observe()

                        if step_eval["placement"]["instantaneous_success"]:
                            stable_count += 1
                        else:
                            stable_count = 0

                        if env.sim.has_gui:
                            time.sleep(max(0.0, env.step_dt - (time.monotonic() - tick_start)))

                    passed = (
                        stable_count >= settings["success"]["stable_steps"]
                        and max_state_err < 0.15
                        and max_obj_err < 0.03
                        and max_tcp_err < 0.03
                    )
                    report.update(
                        passed=passed,
                        steps=len(actions),
                        stable_steps=stable_count,
                        final_metrics=step_eval["placement"],
                        max_state_error_rad=max_state_err,
                        max_object_error_m=max_obj_err,
                        max_tcp_error_m=max_tcp_err,
                        max_forbidden_contact_N=max_contact_n,
                        max_joint_tracking_error_rad=max_tracking_rad,
                        planner_invoked=False,
                        expert_invoked=False,
                        dataset_sha256=sha256_file(args.dataset),
                        camera=recorder.finish(passed),
                    )
                    if not passed:
                        raise RuntimeError(
                            f"Replay failed trajectory fidelity or placement stability checks: {report}"
                        )
            except Exception as exc:
                report.update(passed=False, error=f"{type(exc).__name__}: {exc}")
                raise
            finally:
                try:
                    if env is not None:
                        env.close()
                finally:
                    if args.report:
                        write_json_atomic(args.report, report)
                    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                    shutil.rmtree(runtime_dir, ignore_errors=True)

    return report
