"""SmolVLA policy inference server, action safety filter, and dual-process evaluation orchestrator.

Closed-Loop Dual-Process Architecture:
    ┌───────────────────────────────────────────┐      socketpair       ┌───────────────────────────────────────────┐
    │ Policy Process (.venv Python, policy-gpu) │ ◄───────────────────► │ Sim Worker (ISAAC_PYTHON, simulation-gpu) │
    │   load_smolvla_policy(checkpoint)         │   1. simulation_ready │   Instantiate BaseTask scene              │
    │   predict_action_chunk() -> [k, 7]        │   2. begin(case)      │   Initialize frozen layout or HDF5 state  │
    │   serve_policy_ipc()                      │   3. observation(o_t) │   Step native_action(a_t) @ 10 Hz         │
    │   assess_bridge_integrity()               │   4. actions(a_t..t+k)│   Score physical_metrics & encode 1x MP4  │
    └───────────────────────────────────────────┘                       └───────────────────────────────────────────┘
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
import hashlib
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any

import numpy as np

from ..datasets.manifest import expand_manifest_cases
from ..tasks.registry import get_task
from ..utils.io import (
    LEROBOT_COMMIT,
    PROJECT_ROOT,
    read_json,
    sha256_file,
    verify_source_revision,
    write_json_atomic,
)
from ..utils.runtime import build_simulation_env, get_isaac_python


def compute_observation_fingerprint(observation: dict[str, Any]) -> str:
    """Validate policy-visible observation whitelist/shapes and hash its exact byte payload.

    Guarantees that no auxiliary ground-truth fields enter the policy process and verifies
    byte-for-byte identity across the IPC boundary.

    Args:
        observation: Dictionary containing strictly ``{"state", "front", "wrist", "instruction"}``
            where ``state`` is ``float32 (7,)`` in radians, ``front`` and ``wrist`` are
            ``uint8 (480, 640, 3)`` RGB images, and ``instruction`` is a non-empty string.

    Returns:
        64-character SHA-256 hex digest of ``(state, front, wrist, instruction)``.
    """
    if set(observation) != {"state", "front", "wrist", "instruction"}:
        raise ValueError(
            "Policy observation must contain strictly {'state', 'front', 'wrist', 'instruction'}."
        )

    state = observation["state"]
    if state.shape != (7,) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("Expected finite float32 state[7] in radians.")

    digest = hashlib.sha256(state.tobytes())
    for cam in ("front", "wrist"):
        img = observation[cam]
        if img.shape != (480, 640, 3) or img.dtype != np.uint8 or img.std() < 5.0:
            raise ValueError(f"Expected non-blank uint8 RGB (480, 640, 3) for '{cam}'.")
        digest.update(img.tobytes())

    instruction = observation["instruction"]
    if not isinstance(instruction, str) or not instruction:
        raise ValueError("Observation is missing a non-empty language instruction string.")
    digest.update(instruction.encode("utf-8"))
    return digest.hexdigest()


def to_native_env_action(
    raw_model_action: np.ndarray | list[float],
    measured_state: np.ndarray,
    arm_joint_limits: np.ndarray,
    max_target_offset_rad: float,
) -> np.ndarray:
    """Validate a 7D model action and binarize its gripper command without IK/expert takeover.

    Args:
        raw_model_action: 7D model output ``[q_0..q_5, raw_gripper]`` (radians + continuous scalar).
        measured_state: Current 7D measured joint angles ``[q_0..q_5, finger_joint]`` in radians.
        arm_joint_limits: ``(6, 2)`` lower/upper articulation joint limits in radians.
        max_target_offset_rad: Maximum permissible ``|q_target - q_measured|`` per step (e.g., ``0.15``).

    Returns:
        Validated ``float32 (7,)`` native environment action with ``action[6] in {-1.0, +1.0}``.

    Raises:
        ValueError: If any joint target is non-finite, outside articulation limits, or jumps
            beyond ``max_target_offset_rad`` from the current measured arm configuration.
    """
    raw = np.asarray(raw_model_action, dtype=np.float32)
    if raw.shape != (7,) or not np.isfinite(raw).all():
        raise ValueError("Predicted model action must be finite float32[7].")
    if (raw[:6] < arm_joint_limits[:, 0]).any() or (raw[:6] > arm_joint_limits[:, 1]).any():
        raise ValueError("Predicted joint target lies outside robot articulation limits.")

    max_delta = float(np.abs(raw[:6] - measured_state[:6]).max())
    if max_delta > max_target_offset_rad:
        raise ValueError(
            f"Model joint target offset {max_delta:.6f} rad exceeds guard {max_target_offset_rad} rad"
        )

    native = raw.copy()
    native[6] = 1.0 if raw[6] >= 0.0 else -1.0
    return native


def load_smolvla_policy(checkpoint_dir: Path) -> tuple[Any, Any, Any]:
    """Load a trained SmolVLA checkpoint along with its saved normalization pre/post processors.

    Args:
        checkpoint_dir: Path to ``pretrained_model/`` directory inside a training checkpoint.

    Returns:
        Tuple ``(policy, preprocessor, postprocessor)`` in eval mode.
    """
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(4)
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir, strict=True)

    expected_inputs = {
        "observation.state",
        "observation.images.front",
        "observation.images.wrist",
    }
    if set(policy.config.input_features) != expected_inputs:
        raise ValueError("Checkpoint input features do not match simulation dual-camera contract.")
    if policy.config.action_feature.shape != (7,):
        raise ValueError("Expected 7D joint+gripper policy output.")
    if policy.config.input_features["observation.state"].shape != (7,) or any(
        policy.config.input_features[f"observation.images.{c}"].shape != (3, 480, 640)
        for c in ("front", "wrist")
    ):
        raise ValueError("Checkpoint state or RGB tensor dimensions differ from simulation.")

    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint_dir))
    policy.eval()
    return policy, pre, post


def predict_action_chunk(
    policy: Any,
    pre: Any,
    post: Any,
    observation: dict[str, Any],
    execute_steps: int,
) -> tuple[np.ndarray, float, list[int]]:
    """Run one SmolVLA forward pass and return the leading ``execute_steps`` unnormalized actions.

    Args:
        policy: Loaded ``SmolVLAPolicy`` on GPU.
        pre: Input normalization & tokenization pipeline.
        post: Action unnormalization pipeline restoring radians.
        observation: Validated current simulation observation dictionary.
        execute_steps: Number of steps ``k`` to slice from the ``chunk_size`` (50) window.

    Returns:
        Tuple ``(actions_kx7, latency_s, token_ids)``.
    """
    import torch

    batch: dict[str, Any] = {
        "observation.state": torch.from_numpy(observation["state"].copy()),
        "task": observation["instruction"],
    }
    for cam in ("front", "wrist"):
        batch[f"observation.images.{cam}"] = (
            torch.from_numpy(observation[cam].copy()).permute(2, 0, 1).float() / 255.0
        )

    torch.cuda.synchronize()
    t0 = time.monotonic()
    with torch.inference_mode():
        processed = pre(batch)
        full_chunk = post(policy.predict_action_chunk(processed))
    torch.cuda.synchronize()
    elapsed_s = time.monotonic() - t0

    actions = full_chunk[0, :execute_steps].detach().cpu().numpy().astype(np.float32)
    if actions.shape != (execute_steps, 7) or not np.isfinite(actions).all():
        raise ValueError(f"Invalid predicted action chunk shape/values: {actions.shape}")
    tokens = processed["observation.language.tokens"][0].cpu().tolist()
    return actions, elapsed_s, tokens


def serve_policy_ipc(
    connection: Connection,
    sim_process: subprocess.Popen[Any],
    eval_cfg: dict[str, Any],
    report: dict[str, Any],
    report_path: Path,
    policy: Any,
    pre: Any,
    post: Any,
) -> None:
    """Serve closed-loop action chunk predictions to the simulation child over ``connection``."""
    import torch

    started = time.monotonic()
    sim_ready_seen = False

    while True:
        budget = eval_cfg["run_timeout_s"] if sim_ready_seen else eval_cfg["startup_timeout_s"]
        if time.monotonic() - started > budget:
            raise TimeoutError("Simulation worker exceeded startup or evaluation wall-clock timeout.")

        if not connection.poll(0.5):
            if sim_process.poll() is not None:
                raise RuntimeError(
                    f"Simulation worker exited prematurely with code {sim_process.returncode}."
                )
            continue

        msg = connection.recv()
        sim_ready_seen = True
        kind = msg["kind"]

        if kind == "simulation_ready":
            report["simulation"] = msg["report"]
            write_json_atomic(report_path, report)
            connection.send({"kind": "ack"})
        elif kind == "begin":
            case_id = msg["case"]
            if case_id not in eval_cfg["cases"] or any(
                a["case"] == case_id for a in report["attempts"]
            ):
                raise ValueError(f"Unexpected or duplicate rollout case: {case_id}")
            report["attempts"].append(
                {"case": case_id, "started": datetime.now().astimezone().isoformat()}
            )
            policy.reset()
            torch.manual_seed(eval_cfg["seed"])
            torch.cuda.manual_seed_all(eval_cfg["seed"])
            write_json_atomic(report_path, report)
            connection.send({"kind": "ready"})
        elif kind == "observation":
            case_id, step = msg["case"], msg["step"]
            if case_id != report["attempts"][-1]["case"] or not 0 <= step < eval_cfg["max_steps_per_case"]:
                raise ValueError(f"Out-of-order observation for {case_id} at step {step}")
            fp = compute_observation_fingerprint(msg["observation"])
            if fp != msg["fingerprint"]:
                raise ValueError("IPC observation SHA-256 fingerprint mismatch.")
            if msg["observation"]["instruction"] != eval_cfg["episodes"][case_id]["instruction"]:
                raise ValueError("Observation instruction differs from configured case instruction.")

            count = min(eval_cfg["execute_chunk_steps"], eval_cfg["max_steps_per_case"] - step)
            actions, latency_s, tokens = predict_action_chunk(
                policy, pre, post, msg["observation"], count
            )
            report["requests"].append(
                {
                    "case": case_id,
                    "step": step,
                    "fingerprint": fp,
                    "instruction": msg["observation"]["instruction"],
                    "prediction_seconds": latency_s,
                    "tokens": tokens,
                    "predicted_actions": actions.tolist(),
                }
            )
            connection.send(
                {"kind": "actions", "step": step, "actions": actions, "fingerprint": fp}
            )
        elif kind == "case_end":
            report["cases"].append(msg["report"])
            write_json_atomic(report_path, report)
            connection.send({"kind": "ack"})
            print(
                "[Eval]",
                msg["report"]["case"],
                f"steps={msg['report']['steps']}",
                msg["report"]["termination_reason"],
                flush=True,
            )
        elif kind == "done":
            connection.send({"kind": "ack"})
            return
        else:
            raise ValueError(f"Unknown IPC message kind: {kind!r}")


def assess_bridge_integrity(report: dict[str, Any], eval_cfg: dict[str, Any]) -> bool:
    """Audit post-run trace to verify every executed action originated from the policy server."""
    cases, requests = report["cases"], report["requests"]
    paired = synchronized = passthrough = identity = True

    for case in cases:
        req_rows = [r for r in requests if r["case"] == case["case"]]
        paired &= [(r["step"], r["fingerprint"]) for r in req_rows] == [
            (r["step"], r["fingerprint"]) for r in case["rpc"]
        ]
        by_step = {r["step"]: r for r in req_rows}
        for idx, step_row in enumerate(case["trace"]):
            raw = np.asarray(step_row["raw_action"])
            native = np.asarray(step_row["native_action"])
            pred = by_step[step_row["request_step"]]["predicted_actions"][
                step_row["step"] - step_row["request_step"]
            ]
            identity &= np.array_equal(raw, pred)
            passthrough &= np.array_equal(raw[:6], native[:6]) and native[-1] == (
                1.0 if raw[-1] >= 0.0 else -1.0
            )
            sync = step_row["synchronization"]
            synchronized &= sync["physics_step"] == (idx + 1) * 10 and step_row["step"] == idx
            if idx > 0:
                prev = case["trace"][idx - 1]
                synchronized &= all(
                    sync[k] - prev["synchronization"][k] == 1
                    for k in ("camera_frame", "wrist_frame")
                )
                synchronized &= np.array_equal(step_row["state_before"], prev["state_after"])

    checks = {
        "requested_cases_received": sorted(c["case"] for c in cases) == sorted(eval_cfg["cases"]),
        "both_instructions_delivered": all(
            r["instruction"] == next(c["instruction"] for c in cases if c["case"] == r["case"])
            for r in requests
        ),
        "each_case_actuated": bool(cases) and all(c["steps"] >= 1 for c in cases),
        "new_observation_predicted": bool(cases)
        and all(sum(r["case"] == c["case"] for r in requests) >= 2 for c in cases),
        "repeated_physical_feedback": any(
            c["steps"] >= 2 and len(c["rpc"]) >= 2 for c in cases
        ),
        "ipc_fingerprints_match": bool(paired),
        "model_actions_match_executed_trace": bool(identity),
        "state_camera_physics_pairing": bool(synchronized)
        and all(
            c["observations"] == c["steps"] + 1 and len(c["trace"]) == c["steps"] for c in cases
        ),
        "joint_passthrough_and_gripper_mapping": bool(passthrough),
        "no_expert_or_planner": all(
            not c["expert_invoked"] and not c["planner_invoked"] for c in cases
        ),
    }
    report["bridge_checks"] = checks
    report["all_cases_executed_multiple_steps"] = bool(cases) and all(
        c["steps"] >= 2 for c in cases
    )
    report["all_cases_reached_step_limit"] = bool(cases) and all(
        c["steps"] == eval_cfg["max_steps_per_case"] for c in cases
    )
    return all(checks.values())


def select_dataset_provenance_episodes(
    dataset_root: Path,
    split: str,
    episode_ids: Iterable[str] | None,
    limit: int | None,
) -> dict[str, dict[str, Any]]:
    """Select initial-state evaluation episodes from a converted LeRobot split's ``provenance.json``."""
    prov_path = dataset_root / split / "provenance.json"
    if not prov_path.is_file():
        raise FileNotFoundError(prov_path)

    rows = read_json(prov_path)["episodes"]
    if episode_ids:
        indexed = {r["case"]: r for r in rows}
        missing = set(episode_ids) - indexed.keys()
        if missing:
            raise ValueError(f"Episode IDs not found in '{split}': {sorted(missing)}")
        rows = [indexed[cid] for cid in dict.fromkeys(episode_ids)]
    else:
        prioritized, seen_groups, seen_inst = [], set(), set()
        for r in rows:
            if r["initial_condition_id"] not in seen_groups and r["instruction"] not in seen_inst:
                prioritized.append(r)
                seen_groups.add(r["initial_condition_id"])
                seen_inst.add(r["instruction"])
        chosen_names = {r["case"] for r in prioritized}
        rows = prioritized + [r for r in rows if r["case"] not in chosen_names]

    return {
        r["case"]: {
            "source": str((PROJECT_ROOT / r["source"]).resolve()),
            "sha256": r["sha256"],
            "instruction": r["instruction"],
            "initial_condition_id": r["initial_condition_id"],
        }
        for r in rows[:limit]
    }


def select_frozen_manifest_cases(
    manifest: dict[str, Any],
    scene_cfg: dict[str, Any],
    episode_ids: Iterable[str] | None,
    limit: int | None,
) -> dict[str, dict[str, Any]]:
    """Resolve frozen ``test`` cases from a ``layouts.json`` manifest via :func:`get_task`."""
    task = get_task(scene_cfg)
    available = expand_manifest_cases(manifest, splits=("test",))
    selected_ids = dict.fromkeys(episode_ids) if episode_ids else available
    missing = set(selected_ids) - available.keys()
    if missing:
        raise ValueError(f"Unknown frozen test cases: {sorted(missing)}")

    episodes: dict[str, dict[str, Any]] = {}
    for case_id in list(selected_ids)[:limit]:
        spec = available[case_id]
        settings = task.resolve_episode_settings(scene_cfg, spec)
        if "positions_xy_m" in spec and "slot_positions_xy_m" in settings.get("layout", {}):
            if not np.allclose(
                settings["layout"]["slot_positions_xy_m"],
                spec["positions_xy_m"],
                atol=1e-9,
                rtol=0.0,
            ):
                raise ValueError(f"Resolved world XY drifted from frozen manifest for '{case_id}'.")
        episodes[case_id] = {
            "settings": settings,
            "instruction": scene_cfg["cases"][spec["case"]],
            "initial_condition_id": spec["group"],
        }
    return episodes


def run_closed_loop_evaluation(args: Any) -> dict[str, Any]:
    """Run closed-loop policy evaluation across frozen test layouts or recorded initial snapshots."""
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output.resolve()
    base_eval_cfg = read_json(args.config)

    if args.test_manifest:
        manifest = read_json(args.test_manifest)
        scene_hash = sha256_file(args.scene)
        if scene_hash != manifest.get("scene_sha256"):
            raise ValueError("Scene JSON SHA-256 does not match --test-manifest scene_sha256.")
        episodes = select_frozen_manifest_cases(
            manifest, read_json(args.scene), args.episode, args.limit
        )
        base_eval_cfg.update(
            test_manifest=str(args.test_manifest.resolve()),
            test_manifest_sha256=sha256_file(args.test_manifest),
            scene_sha256=scene_hash,
            preparation_steps=int(base_eval_cfg.get("preparation_steps", 20)),
        )
    else:
        episodes = select_dataset_provenance_episodes(
            args.dataset, args.split, args.episode, args.limit or 6
        )

    if not episodes:
        raise ValueError("No evaluation episodes were selected.")

    model_cfg = read_json(checkpoint / "config.json")
    exec_steps = args.execute_chunk_steps or model_cfg["n_action_steps"]
    if not 1 <= exec_steps <= model_cfg["chunk_size"]:
        raise ValueError("execute_chunk_steps must lie within [1, model chunk_size].")

    eval_cfg = base_eval_cfg | {
        "episodes": episodes,
        "cases": list(episodes),
        "split": args.split,
        "execute_chunk_steps": exec_steps,
        "save_video": not args.no_video,
    }

    sim_python = get_isaac_python()
    lerobot_rev = verify_source_revision("lerobot", LEROBOT_COMMIT)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.policy_gpu),
        HF_HUB_OFFLINE="1",
        HF_HOME=str(PROJECT_ROOT / ".cache" / "huggingface"),
        TORCH_HOME=str(PROJECT_ROOT / ".cache" / "torch"),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_DISABLE_TELEMETRY="1",
    )

    report: dict[str, Any] = {
        "attempts": [],
        "cases": [],
        "requests": [],
        "config": eval_cfg,
        "status": "running",
        "started": datetime.now().astimezone().isoformat(),
        "checkpoint": str(checkpoint),
        "policy_weight_sha256": sha256_file(checkpoint / "model.safetensors"),
        "lerobot_commit": lerobot_rev,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    result_path = output_dir / "result.json"
    write_json_atomic(result_path, report)

    with tempfile.TemporaryDirectory(prefix="runtime-eval-", dir=output_dir) as tmp_dir:
        runtime_dir = Path(tmp_dir)
        runtime_cfg_path = runtime_dir / "config.json"
        write_json_atomic(runtime_cfg_path, eval_cfg)
        sim_proc: subprocess.Popen[Any] | None = None
        sim_log = runtime_dir / "simulation.log"

        try:
            policy, pre, post = load_smolvla_policy(checkpoint)
            sock_parent, sock_child = socket.socketpair()
            with Connection(sock_parent.detach()) as conn, sock_child:
                child_fd = sock_child.fileno()
                worker_cmd = [
                    str(sim_python),
                    "-B",
                    "-m",
                    "isaac_vla_lab.policies.sim_rollout_worker",
                    "--config",
                    str(runtime_cfg_path),
                    "--pipe-fd",
                    str(child_fd),
                    "--runtime",
                    str(runtime_dir),
                    "--output",
                    str(output_dir),
                    "--cases",
                    ",".join(episodes),
                    "--view",
                    args.view,
                    "--device",
                    "cpu",
                    "--viz",
                    "none" if args.view == "none" else "kit",
                ]
                with sim_log.open("w", encoding="utf-8") as log_stream:
                    sim_proc = subprocess.Popen(
                        worker_cmd,
                        pass_fds=(child_fd,),
                        stdout=log_stream,
                        stderr=log_stream,
                        env=build_simulation_env(args.simulation_gpu, headless=(args.view == "none")),
                    )
                sock_child.close()
                serve_policy_ipc(conn, sim_proc, eval_cfg, report, result_path, policy, pre, post)
                if sim_proc.wait(timeout=60) != 0:
                    raise RuntimeError("Simulation rollout worker exited with non-zero status.")

            assess_bridge_integrity(report, eval_cfg)
            mandatory_checks = (
                "requested_cases_received",
                "ipc_fingerprints_match",
                "model_actions_match_executed_trace",
                "state_camera_physics_pairing",
                "joint_passthrough_and_gripper_mapping",
                "no_expert_or_planner",
            )
            if not all(report["bridge_checks"][k] for k in mandatory_checks):
                raise RuntimeError(f"Evaluation bridge audit failed: {report['bridge_checks']}")

            report["status"] = "complete"
            report["task_successes"] = sum(int(c["task_success"]) for c in report["cases"])
            report["task_attempts"] = len(report["cases"])
            print(
                f"Closed-loop evaluation complete: {report['task_successes']}/{report['task_attempts']} succeeded.",
                flush=True,
            )
        except Exception as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if sim_log.exists():
                report["simulation_log_tail"] = sim_log.read_text(errors="replace")[-6000:]
            raise
        finally:
            if sim_proc is not None and sim_proc.poll() is None:
                sim_proc.terminate()
                try:
                    sim_proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    sim_proc.kill()
                    sim_proc.wait()
            write_json_atomic(result_path, report)

    return report
