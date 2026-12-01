# Benchmark Results (`red-right-script-v1`)

This document summarizes the verified single-instruction baseline retained in `datasets/red-right-script-v1/` and `outputs/red-right-script-v1/`.

---

## 1. Dataset Provenance (`datasets/red-right-script-v1/`)

- **Task**: `"Put the red cube into the right tray."` (`configs/tasks/red_right.json`, `configs/env/color_tray_sorting.json`)
- **Initial-State Split** (`layouts.json`, seed `42019`): `15 × 15` uniform red-cube world XY grid (`7.14 mm` minimum spacing) around `(-0.14, 0.0) m` with green `(0.01, 0.0) m` and blue `(0.16, 0.0) m` fixed; partitioned across `3 × 3` spatial regions into **120 train**, **24 validation**, and **36 frozen test** layouts.
- **Collector**: Scripted Expert + cuRobo (`10 Hz`, 20-step open-gripper settle).
  - **144 / 144** episodes collected with zero failures (`309–316` steps, median `310`), `0.0 N` forbidden contact across all episodes, and `< 0.001 mm` settled XY deviation from manifest coordinates.
  - Exported to LeRobot v3 (`37,310` train frames and `7,460` validation frames per camera at `10 fps`, max sampled H.264 RGB decode MAE `1.40 / 255`).
  - Audit records: `outputs/red-right-script-v1/collection/{collection,experiment,result}.json`.

---

## 2. SmolVLA Fine-Tuning (`outputs/red-right-script-v1/training/`)

- **Prepared Workspace**: `prepared_workspace_120ep/` (merged 120 train + 24 validation view with train-only `stats.json` and initialized SmolVLA config/processors)
- **Base Model**: `lerobot/smolvla_base` (`5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6`) + `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (`4cde9d208e19519c36917aa170fffc7e381aa0ad`)
- **Configuration** (`configs/train/smolvla.json`): Dual-GPU BF16, per-GPU batch `16` (effective batch `32`), `20,000` optimizer steps, `1,000` warmup steps, learning rate `1e-4`, seed `5005`, vision encoder frozen, action chunk window `50` / execution window `5`, normalization statistics computed exclusively over the 120 training episodes.
- **Validation Curve** (`smolvla_120ep_20k_steps/train_summary.json`): Lowest offline validation loss **`0.0142`** achieved at step **`20,000`** (`checkpoints/best -> 020000`).

---

## 3. Closed-Loop Frozen Test Evaluation (`outputs/red-right-script-v1/evaluation/smolvla_120ep_36test_chunk5/`)

Evaluated `smolvla_120ep_20k_steps/checkpoints/best/pretrained_model` closed-loop across all **36 frozen test layouts** (`execute_chunk_steps = 5`, inference seed `5005`, `10 Hz` control, `450`-step budget, `0.15 rad` per-step joint-offset guard, and `>= 10` consecutive steps of full 8-corner tray placement stability):

| Metric | Value |
| --- | --- |
| **Closed-Loop Task Success Rate** | **32 / 36 (88.9%)** |
| Step-Limit Timeouts (`450` steps) | 2 (`test-red-005`, `test-red-014`) |
| Joint-Offset Guard Rejections (`> 0.15 rad`) | 2 (`test-red-012`, `test-red-032`) |
| Forbidden Contact / Non-Target Violations | 0 |
| IPC & Bridge Integrity Checks | All passed (zero expert/planner invocations) |

Per-episode `10 fps` side-by-side (`front | wrist`) MP4 rollouts, consolidated `rollout-1x.mp4`, and full step-level telemetry are stored in `outputs/red-right-script-v1/evaluation/smolvla_120ep_36test_chunk5/`.

---

## 4. Pinned Environment Provenance

- **LeRobot Commit**: `7e241bd630a3719a56157a497ce5d08f244784f1` (`v0.6.1`)
- **cuRobo Commit / Patched Tree**: `8f04ce7d5cb35377120e7ab42800670f66284ac9` / `488794e8fe22250619c6876f05d4df592d74b8b2`
- **UR5e + Robotiq USD Wrapper SHA-256**: `c560ad29f84b61cef1bcf1e2ab3258dc148f6a2e241d288f9e7be528ac4e93b9`
- **Scene Config SHA-256**: `f6bb3d9740d6635fa5961ab81b86caf09fedf2dc8957d683b7b227937b1821ba`
