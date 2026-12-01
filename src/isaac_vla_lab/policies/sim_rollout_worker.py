"""Isaac Lab closed-loop rollout worker applying SmolVLA joint actions and recording 10 fps video.

Rollout Loop (10 Hz Control Clock):
    1. Instantiate BaseTask scene once -> reuse across all requested evaluation cases
    2. Initialize case from frozen world layout (20-step settle) or recorded HDF5 initial_state
    3. Capture o[0] -> write frame 0 to 1280x520 (front | wrist) 10 fps H.264 MP4 stream
    4. Request k-step action chunk from policy server over inherited socketpair
    5. Validate each step via to_native_env_action() -> env.step() -> score via BaseTask
    6. Terminate early on >= 10 consecutive stable placement steps, action guard, or contact guard
"""

from __future__ import annotations

import argparse
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import h5py
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

from ..envs.cameras import calibrate_and_warm_cameras, set_viewport_camera
from ..envs.recorder import EpisodeRecorder
from ..envs.robot import ARM_JOINTS, measurable_robot_state, tcp_pose_b
from ..envs.state import (
    read_initial_state_hdf5,
    restore_simulation_state,
    verify_recorded_robot_contract,
)
from ..tasks.registry import get_task
from ..utils.io import read_json, sha256_file, write_json_atomic
from ..utils.runtime import configure_omniverse_runtime
from .evaluator import compute_observation_fingerprint, to_native_env_action


class RealtimeSideBySideVideo:
    """Streaming FFmpeg H.264 encoder compositing synchronized ``front`` and ``wrist`` RGB views."""

    def __init__(self, mp4_path: Path, instruction: str, case_id: str, dt_s: float) -> None:
        """Start an ``ffmpeg`` subprocess accepting ``1280x520`` ``rgb24`` frames at ``1 / dt_s`` fps."""
        from PIL import ImageFont

        self.mp4_path = mp4_path
        self.instruction = instruction
        self.case_id = case_id
        self.dt_s = dt_s
        self.frames = 0
        self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                "1280x520",
                "-framerate",
                str(1.0 / dt_s),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "fast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4_path),
            ],
            stdin=subprocess.PIPE,
        )

    def write_frame(self, images: dict[str, np.ndarray], step_idx: int) -> None:
        """Composite ``front`` (left) and ``wrist`` (right) beneath a 40 px header bar."""
        from PIL import Image, ImageDraw

        canvas = Image.new("RGB", (1280, 520))
        canvas.paste(Image.fromarray(images["front"]), (0, 40))
        canvas.paste(Image.fromarray(images["wrist"]), (640, 40))

        header = (
            f"{self.instruction}   |   {self.case_id}   |   "
            f"t={step_idx * self.dt_s:.1f}s   |   front / wrist"
        )
        ImageDraw.Draw(canvas).text((8, 8), header, font=self.font, fill="white")
        assert self.process.stdin is not None
        self.process.stdin.write(canvas.tobytes())
        self.frames += 1

    def close(self) -> dict[str, Any]:
        """Close stdin, wait for FFmpeg completion, and return stream metadata."""
        assert self.process.stdin is not None
        self.process.stdin.close()
        if self.process.wait(timeout=60) != 0:
            raise RuntimeError(f"FFmpeg failed while encoding {self.mp4_path}")
        return {
            "path": str(self.mp4_path),
            "fps": 1.0 / self.dt_s,
            "frames": self.frames,
            "duration_s": self.frames * self.dt_s,
            "playback_speed": 1,
            "duplicated_frames": 0,
        }


def _rpc_exchange(conn: Connection, payload: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Send a synchronous IPC request to ``evaluator.py`` while keeping physics paused."""
    conn.send(payload)
    if not conn.poll(timeout_s):
        raise TimeoutError(f"Timed out waiting {timeout_s}s for policy IPC response.")
    return conn.recv()


def _initialize_episode(
    env: Any,
    task: Any,
    eval_cfg: dict[str, Any],
    case_spec: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reset ``env`` to either a frozen layout or a saved HDF5 initial snapshot."""
    if "settings" in case_spec:
        settings = case_spec["settings"]
        if settings["control_dt_s"] != eval_cfg["control_dt_s"]:
            raise ValueError("Case control_dt_s disagrees with evaluation config.")
        task.configure_episode(env, settings, case_spec["instruction"], env.playback_view)
        expected_q = measurable_robot_state(env)[0].cpu().numpy().copy()
        details = task.apply_frozen_layout(env, settings, int(eval_cfg["preparation_steps"]))
        return expected_q, details

    src_path = Path(case_spec["source"])
    if sha256_file(src_path) != case_spec["sha256"]:
        raise ValueError(f"Source HDF5 SHA-256 mismatch: {src_path}")

    with h5py.File(src_path, "r") as src:
        verify_recorded_robot_contract(src)
        if (
            src.attrs["split"] != eval_cfg["split"]
            or src.attrs["initial_condition_id"] != case_spec["initial_condition_id"]
        ):
            raise ValueError("Source HDF5 split or initial_condition_id mismatch.")
        settings = json.loads(src.attrs["task_settings"])
        task.configure_episode(env, settings, str(src.attrs["language"]), env.playback_view)
        restore_simulation_state(env, read_initial_state_hdf5(src["initial_state"], env.device))
        return src["observations/robot_state"][0], {}


def run_single_rollout_case(
    env: Any,
    task: Any,
    conn: Connection,
    eval_cfg: dict[str, Any],
    case_id: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Execute one bounded closed-loop policy rollout and return its audit record."""
    spec = eval_cfg["episodes"][case_id]
    expected_q, init_details = _initialize_episode(env, task, eval_cfg, spec)

    init_err = float(np.abs(measurable_robot_state(env)[0].cpu().numpy() - expected_q).max())
    if init_err > 1e-4:
        raise RuntimeError(f"Initial robot joint state deviated by {init_err:.6f} rad.")

    calibrate_and_warm_cameras(env, env.settings)
    set_viewport_camera(env, env.settings, env.playback_view)
    task.snapshot_settled_objects(env)

    arm_ids = [env.scene["robot"].joint_names.index(j) for j in ARM_JOINTS]
    joint_limits = env.scene["robot"].data.joint_pos_limits.torch[0, arm_ids].cpu().numpy().copy()

    case_dir = output_dir / "cases" / case_id
    recorder = EpisodeRecorder(env, case_dir, task=task)
    recorder.observe()

    save_video = bool(eval_cfg["save_video"])
    if not save_video:
        recorder.save_images("initial")

    release_w: torch.Tensor | None = None
    last_gripper = 1.0
    stable_count = 0

    case_row: dict[str, Any] = {
        "case": case_id,
        "instruction": env.language,
        "initial_condition_id": spec["initial_condition_id"],
        "initial_state_error_rad": init_err,
        "trace": [],
        "rpc": [],
        "task_success": False,
        "termination_reason": "step_limit",
        "expert_invoked": False,
        "planner_invoked": False,
        **init_details,
    }

    # Pre-flight check of contact/scoring sensors before registering the policy attempt.
    idle_act = np.r_[measurable_robot_state(env)[0, :6].cpu().numpy(), 1.0]
    task.evaluate_step_safety_and_success(
        env, idle_act, None, eval_cfg["max_tracking_error_rad"]
    )

    ack = _rpc_exchange(conn, {"kind": "begin", "case": case_id}, eval_cfg["rpc_timeout_s"])
    if ack["kind"] != "ready":
        raise RuntimeError("Policy server did not acknowledge episode start.")

    video: RealtimeSideBySideVideo | None = None
    try:
        if save_video:
            video = RealtimeSideBySideVideo(
                case_dir / "policy-1x.mp4", env.language, case_id, env.step_dt
            )
            video.write_frame(recorder.latest_images, 0)

        while recorder.count < eval_cfg["max_steps_per_case"]:
            obs = {
                "state": measurable_robot_state(env)[0].cpu().numpy().astype(np.float32),
                "front": recorder.latest_images["front"],
                "wrist": recorder.latest_images["wrist"],
                "instruction": env.language,
            }
            fp = compute_observation_fingerprint(obs)
            req_step = recorder.count
            rpc_t0 = time.monotonic()

            resp = _rpc_exchange(
                conn,
                {
                    "kind": "observation",
                    "case": case_id,
                    "step": req_step,
                    "observation": obs,
                    "fingerprint": fp,
                },
                eval_cfg["rpc_timeout_s"],
            )
            if resp["kind"] != "actions" or resp["step"] != req_step or resp["fingerprint"] != fp:
                raise RuntimeError("Policy response step/fingerprint mismatch.")
            case_row["rpc"].append(
                {"step": req_step, "fingerprint": fp, "seconds": time.monotonic() - rpc_t0}
            )

            for raw_act in resp["actions"]:
                tick_t0 = time.monotonic()
                if not env.sim.is_running():
                    case_row["termination_reason"] = "viewer_closed"
                    break

                state_before = measurable_robot_state(env)[0].cpu().numpy().copy()
                try:
                    native_act = to_native_env_action(
                        raw_act, state_before, joint_limits, eval_cfg["max_target_offset_rad"]
                    )
                except ValueError as err:
                    case_row.update(
                        termination_reason="model_action_rejected",
                        rejected_action=raw_act.tolist(),
                        rejected_state=state_before.tolist(),
                        rejection=str(err),
                    )
                    break

                if last_gripper < 0.0 and native_act[6] > 0.0:
                    release_w = (
                        tcp_pose_b(env)[0, :3] + env.scene["robot"].data.root_pos_w.torch[0]
                    ).clone()
                last_gripper = float(native_act[6])

                env.step(torch.from_numpy(native_act).to(env.device).unsqueeze(0))
                recorder.count += 1
                recorder.observe()

                if video is not None:
                    video.write_frame(recorder.latest_images, recorder.count)

                metrics = task.evaluate_step_safety_and_success(
                    env, native_act, release_w, eval_cfg["max_tracking_error_rad"]
                )
                if release_w is not None and metrics["placement"]["instantaneous_success"]:
                    stable_count += 1
                else:
                    stable_count = 0

                case_row["trace"].append(
                    {
                        "step": recorder.count - 1,
                        "request_step": req_step,
                        "raw_action": raw_act.tolist(),
                        "native_action": native_act.tolist(),
                        "state_before": state_before.tolist(),
                        "state_after": measurable_robot_state(env)[0].cpu().numpy().tolist(),
                        "synchronization": recorder.observations[-1],
                        "metrics": metrics,
                    }
                )

                if metrics["guard_reason"]:
                    case_row["termination_reason"] = f"physical_guard: {metrics['guard_reason']}"
                    break
                if stable_count >= env.settings["success"]["stable_steps"]:
                    case_row.update(termination_reason="task_success", task_success=True)
                    break
                if env.sim.has_gui:
                    time.sleep(max(0.0, env.step_dt - (time.monotonic() - tick_t0)))

            if case_row["termination_reason"] != "step_limit":
                break
    finally:
        if video is not None:
            case_row["video"] = video.close()
        case_row.update(recorder.finish(case_row["task_success"], save_final_images=not save_video))
        case_row["steps"] = recorder.count
        case_row["release_tcp_w"] = None if release_w is None else release_w.tolist()
        case_row["stable_steps"] = stable_count

    return case_row


def main() -> None:
    """Entrypoint invoked by ``evaluator.py`` inside the ``ISAAC_PYTHON`` environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pipe-fd", type=int, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--view", choices=["none", "front", "wrist"], default="none")
    add_launcher_args(parser)
    args = parser.parse_args()

    eval_cfg = read_json(args.config)
    case_list = args.cases.split(",")
    if not set(case_list) <= set(eval_cfg["cases"]):
        raise ValueError("Worker received case IDs outside eval_cfg['cases'].")

    configure_omniverse_runtime(args.runtime)
    conn = Connection(args.pipe_fd)
    worker_report: dict[str, Any] = {
        "python": sys.executable,
        "cases": [],
        "expert_invoked": False,
        "planner_invoked": False,
    }

    first_spec = eval_cfg["episodes"][case_list[0]]
    if "settings" in first_spec:
        first_settings = first_spec["settings"]
    else:
        with h5py.File(first_spec["source"], "r") as src:
            first_settings = json.loads(src.attrs["task_settings"])

    task = get_task(first_settings)
    scene_cfg = task.make_env_cfg(args.device, args.runtime, first_settings)
    env = None

    try:
        with launch_simulation(scene_cfg, args):
            try:
                env = instantiate(scene_cfg)
                env.settings = first_settings
                env.playback_view = args.view
                worker_report.update(
                    control_dt_s=env.step_dt,
                    physics_dt_s=scene_cfg.sim.dt,
                    front=first_settings["front_camera"],
                    wrist=first_settings["wrist_camera"],
                    cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                )
                _rpc_exchange(
                    conn,
                    {"kind": "simulation_ready", "report": dict(worker_report)},
                    eval_cfg["rpc_timeout_s"],
                )
                for cid in case_list:
                    row = run_single_rollout_case(env, task, conn, eval_cfg, cid, args.output)
                    worker_report["cases"].append(row)
                    _rpc_exchange(
                        conn, {"kind": "case_end", "report": row}, eval_cfg["rpc_timeout_s"]
                    )
                _rpc_exchange(conn, {"kind": "done"}, eval_cfg["rpc_timeout_s"])
            finally:
                write_json_atomic(args.runtime / "sim-result.json", worker_report)
                if env is not None:
                    env.close()
    except Exception as exc:
        worker_report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json_atomic(args.runtime / "sim-result.json", worker_report)
        conn.close()


if __name__ == "__main__":
    main()
