# Isaac VLA Lab: End-to-End SmolVLA Manipulation in Isaac Lab 3.0

<p align="center">
  <img src="docs/assets/red_right_rollout.gif" alt="Closed-loop SmolVLA rollout on unseen test layout" width="880" />
  <br />
  <em>Closed-loop <b>SmolVLA</b> rollout on an unseen frozen test layout: <b>"Put the red cube into the right tray."</b><br />
  Left: fixed <code>front</code> RGB camera (640×480) &nbsp;|&nbsp; Right: articulated <code>wrist</code> RGB camera (640×480) &nbsp;|&nbsp; <a href="docs/assets/red_right_rollout.mp4">🎬 Watch Full 10 fps MP4 Video</a></em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Isaac_Sim-6.2.0.0-76B900?logo=nvidia&logoColor=white" alt="Isaac Sim 6.2.0.0" />
  <img src="https://img.shields.io/badge/Isaac_Lab-3.0.0-76B900?logo=nvidia&logoColor=white" alt="Isaac Lab 3.0.0" />
  <img src="https://img.shields.io/badge/cuRobo-CUDA_13.0-008080" alt="cuRobo CUDA 13" />
  <img src="https://img.shields.io/badge/LeRobot-v0.6.1-FFD21E?logo=huggingface&logoColor=black" alt="LeRobot v0.6.1" />
  <img src="https://img.shields.io/badge/Policy-SmolVLA_(BF16)-2563EB" alt="SmolVLA" />
  <br />
  <img src="https://img.shields.io/badge/Frozen_Test_Success-88.9%25_(32%2F36)-16A34A" alt="Test Success 88.9%" />
  <a href="https://huggingface.co/datasets/maxlium/isaac-vla-lab-red-right"><img src="https://img.shields.io/badge/Dataset-isaac--vla--lab--red--right-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Dataset" /></a>
  <a href="https://huggingface.co/maxlium/smolvla-isaac-vla-lab-red-right"><img src="https://img.shields.io/badge/Best_Model-smolvla--red--right-FF9D00?logo=huggingface&logoColor=white" alt="Hugging Face Best Model" /></a>
</p>

**Isaac VLA Lab** is a clean, reproducible, end-to-end **Vision-Language-Action (VLA)** tabletop manipulation benchmark built around a **UR5e** 6-DoF robot arm equipped with a **Robotiq 2F-85** parallel-jaw gripper and dual RGB cameras (`front` + `wrist`).

This README walks through the complete, verified closed loop for our foundational single-instruction benchmark task:

> **Task Instruction**: `"Put the red cube into the right tray."` (`configs/tasks/red_right.json`)

Every stage—from **stratified zero-overlap spatial sampling**, **collision-free cuRobo expert collection**, and **deterministic HDF5 replay verification** to **LeRobot v3 H.264 dataset conversion**, **leak-free multi-GPU SmolVLA fine-tuning**, and **dual-process closed-loop evaluation**—is self-contained, auditable by SHA-256 provenance, and ready for step-by-step VS Code debugging.

---

## Table of Contents

1. [Task Overview & Visual Walkthrough](#1-task-overview--visual-walkthrough)
2. [End-to-End Pipeline & Dual-Process Architecture](#2-end-to-end-pipeline--dual-process-architecture)
3. [Reference Hardware & Dual Virtual Environments](#3-reference-hardware--dual-virtual-environments)
4. [Environment Installation Guide](#4-environment-installation-guide)
5. [Reproducing the `"Put the red cube into the right tray."` Pipeline](#5-reproducing-the-put-the-red-cube-into-the-right-tray-pipeline)
6. [Quantitative Results & Analysis (`red-right-script-v1`)](#6-quantitative-results--analysis-red-right-script-v1)
7. [Repository Layout & Interactive VS Code Debugging](#7-repository-layout--interactive-vs-code-debugging)

---

## 1. Task Overview & Visual Walkthrough

### Closed-Loop Execution Progression

During evaluation, **no motion planner (`cuRobo`), scripted waypoint logic, or ground-truth object pose is ever exposed to the policy**. At `10 Hz` (`control_dt_s = 0.1 s`), the learned **SmolVLA** policy observes only the two `640 × 480` RGB streams, the 7D proprioceptive joint vector, and the natural-language string `"Put the red cube into the right tray."`, predicting `50`-step action chunks and executing `5` steps (`0.5 s`) per closed-loop query:

<p align="center">
  <img src="docs/assets/rollout_filmstrip.png" alt="5-stage dual-camera rollout progression" width="960" />
</p>

### Scene Geometry, Coordinate Convention & Success Criteria

- **World Coordinate Frame (`_w`)**: Tabletop surface at `z = 0.75 m`. The **UR5e** base sits at `(-0.50, 0.00, 0.75) m` facing **`+X`**, so **robot left = `+Y`** `(0.01, +0.25) m` and **robot right = `-Y`** `(0.01, -0.25) m`. *(Note: Because the fixed `front` camera sits at `(+1.25, 0.0, 1.60) m` looking back toward `-X`, the robot's right tray `-Y` appears on the left half of the `front` image.)*
- **Dynamic Objects**: Three `4.0 cm` rigid cubes (`red`, `green`, `blue`). In the `red_right` benchmark, `green` `(0.01, 0.00) m` and `blue` `(0.16, 0.00) m` act as static visual/physical distractors while `red` is sampled across a `15 × 15` grid (`±5 cm` around `(-0.14, 0.00) m`, `7.14 mm` grid spacing).
- **Observation & Action Contract (`10 Hz` control / `100 Hz` PhysX)**:

| Stream | LeRobot Key | Shape & Dtype | Physical Meaning | Fed to Policy? |
| :--- | :--- | :--- | :--- | :---: |
| **Proprioception** | `observation.state` | `float32 (7,)` | 6 UR5e joint angles (`rad`) + Robotiq `finger_joint` (`rad`) | Yes |
| **Front Camera** | `observation.images.front` | `uint8 (480, 640, 3)` | Fixed third-person RGB sensor (`front_v1`, `f = 20 mm`) | Yes |
| **Wrist Camera** | `observation.images.wrist` | `uint8 (480, 640, 3)` | Gripper-mounted RGB sensor (`wrist_outer_v1`, `f = 20 mm`) | Yes |
| **Instruction** | `task` | `str` | `"Put the red cube into the right tray."` | Yes |
| **Control Action** | `action` | `float32 (7,)` | 6 absolute arm joint targets (`rad`) + binary gripper (`+1` open, `-1` close) | Output |
| **Physics Audit** | *(Native HDF5 only)* | `initial_state/*`, `auxiliary/*` | Exact PhysX snapshot, ground-truth cube SE(3) poses & TCP pose | **Never** |

- **Physical Success Definition**: An episode succeeds (`task_success`) **only** when all 8 corners of the red cube lie inside the right tray's inner bounds (`0.24 × 0.24 m`, `5 mm` margin), resting on the tray floor (`< 0.05 m/s` linear speed), with the gripper open, retreated `>= 10 cm` from the release point, zero forbidden arm/table collisions (`< 0.5 N`), and zero disturbance to the green/blue cubes (`< 5 mm`), sustained continuously for **`>= 10` consecutive steps (`1.0 s`)**.

---

## 2. End-to-End Pipeline & Dual-Process Architecture

```mermaid
flowchart LR
    A["01 Manifest<br/>15x15 Stratified Grid<br/>120 Train / 24 Val / 36 Test"] --> B["02a Script + cuRobo<br/>Collision-Free Expert<br/>Native .hdf5 (13.8 GB)"]
    B --> C["02e Replay Audit<br/>Open-Loop Physics<br/>Determinism Check"]
    B --> D["03 Convert LeRobot v3<br/>10 fps H.264 (crf=18, g=2)<br/>Parquet + MP4 (797 MB)"]
    D --> E["04 SmolVLA Fine-Tune<br/>Train-Only Stats + BF16<br/>20,000 Steps (2x RTX 4090)"]
    A -. "36 Frozen Test Layouts<br/>(Zero Expert Demos)" .-> F["05 Closed-Loop Eval<br/>Dual-Process IPC Rollout<br/>32 / 36 (88.9%) Success"]
    E --> F
```

### Why Dual-Process IPC During Evaluation?

Omniverse Kit / Isaac Sim (`CUDA 13.0` + PhysX/Vulkan libraries) and HuggingFace / LeRobot (`CUDA 12.8` + `torchcodec` / `transformers`) have conflicting native C++ shared libraries if imported into a single Python process. Stage `05` bridges the two environments cleanly over an anonymous kernel `socketpair` IPC channel with SHA-256 observation fingerprinting:

```mermaid
sequenceDiagram
    participant Sim as Simulation Worker ($ISAAC_PYTHON, GPU 0)<br/>Isaac Sim 6.2 + Isaac Lab 3.0
    participant Pol as Policy Server (.venv Python, GPU 1)<br/>LeRobot v0.6.1 + SmolVLA (BF16)

    Sim->>Pol: kind="simulation_ready" (camera & dt contract)
    Pol-->>Sim: kind="ack"
    Sim->>Pol: kind="begin" (case="test-red-001-red-right")
    Note over Pol: policy.reset() + seed(5005)
    Pol-->>Sim: kind="ready"
    loop Every 5 control steps (0.5 s @ 10 Hz)
        Sim->>Pol: kind="observation" (front RGB, wrist RGB, 7D state, SHA-256)
        Note over Pol: Predict 50-step chunk (~0.23 s)<br/>Slice leading 5 actions [5 x 7]
        Pol-->>Sim: kind="actions" (5x7 joint targets + matching SHA-256)
        Note over Sim: Step PhysX 5x (50 substeps)<br/>Check 0.15 rad guard & tray placement
    end
    Sim->>Pol: kind="case_end" (task_success=True, 248 steps, MP4 saved)
```

---

## 3. Reference Hardware & Dual Virtual Environments

All datasets, training checkpoints, wall-clock timings, and evaluation videos in this repository were produced and verified on the following workstation:

### Host System Specifications

| Component | Specification |
| :--- | :--- |
| **Operating System** | Ubuntu `24.04.5 LTS` (Noble Numbat), Linux Kernel `6.8.0-149-generic` (`x86_64`) |
| **CPU** | `AMD EPYC 7443` 24-Core Processor (`24` physical cores) |
| **System Memory** | `125 GiB` RAM |
| **GPUs** | `2 × NVIDIA GeForce RTX 4090` (`24 GB` VRAM each, Compute Capability `8.9`) |
| **NVIDIA Driver & CUDA** | Driver `610.43.02`, Host CUDA Toolkit `13.1` (`/usr/local/cuda`) |
| **Host Tooling** | `uv 0.13.7`, `FFmpeg 6.1.1-3ubuntu5`, `Miniforge3` (`conda`) |

### Isolated Dual-Environment Software Stack

To prevent Omniverse Kit and HuggingFace training dependencies from colliding, the project uses **two dedicated Python 3.12 environments**:

| Aspect | 1. Simulation & Planning Environment (`$ISAAC_PYTHON`) | 2. Learning & Policy Environment (`.venv`) |
| :--- | :--- | :--- |
| **Manager & Path** | Conda / Miniforge3 (`~/miniforge3/envs/max-isaac`) | `uv` locked virtualenv (`<repo>/.venv`) |
| **Python Version** | `Python 3.12.16` | `Python 3.12.3` |
| **PyTorch & CUDA** | `torch 2.11.0+cu130` (`CUDA 13.0`) | `torch 2.11.0+cu128` (`CUDA 12.8`) |
| **Core Packages** | `isaacsim 6.2.0.0`, `isaaclab 3.0.0`, `warp-lang 1.17.0` | `lerobot 0.6.1`, `accelerate 1.16.0`, `transformers 5.5.4`, `safetensors 0.8.0` |
| **Motion / Video** | `nvidia_curobo 0.7.7.post1.dev6` (`third_party/curobo`) | `torchcodec 0.11.0` (decode), `av 15.1.0` / PyAV (H.264 encode) |
| **Pipeline Stages** | `02a` Collect, `02e` Replay, `05` Sim Rollout Worker | `01` Manifest, `03` Convert, `04` Train, `05` Policy Server |

### Upstream Frameworks & Pretrained Models

- **Physics & Sensor Simulator**: [NVIDIA Isaac Sim `6.2.0`](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html) & [NVIDIA Isaac Lab `v3.0.0`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0)
- **GPU Motion Planner**: [NVlabs/curobo](https://github.com/NVlabs/curobo/tree/ebb71702f3f70e767f40fd8e050674af0288abe8) (with local [CUDA 13 compatibility patch](configs/collectors/curobo/curobo-cuda13.patch))
- **Robot Learning Framework**: [huggingface/lerobot (`v0.6.1`)](https://github.com/huggingface/lerobot/tree/v0.6.1)
- **Pretrained VLA Policy**: [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6)
- **Vision-Language Backbone**: [HuggingFaceTB/SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad)

---

## 4. Environment Installation Guide

> **Server Compatibility Note**: Commands below auto-detect your Conda root and GPU architecture (`RTX 3090 / 4090 / A100 / H100`). Single-GPU servers (`1 × 24 GB+ VRAM`) are fully supported—simply pass `--gpus 0` during collection/training and `--policy-gpu 0 --simulation-gpu 0` during evaluation.

### Prerequisites (Ubuntu 22.04 / 24.04 x86_64, NVIDIA Driver >= 580.65)

Requires [Conda / Miniforge](https://github.com/conda-forge/miniforge) and [CUDA Toolkit `13.x`](https://developer.nvidia.com/cuda-downloads) (`nvcc`, used once in Step 4.2 to compile `cuRobo`):

```bash
# 1. Install host build & video utilities (skip if on a shared server where cmake & ffmpeg already exist)
sudo apt update && sudo apt install -y git cmake build-essential ffmpeg fonts-dejavu-core

# 2. Install uv (fast Python package & environment manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || true

# 3. Clone this repository
git clone https://github.com/Maxlium/isaac-vla-lab.git
cd isaac-vla-lab
```

---

### Step 4.1: Create `max-isaac` (`Isaac Sim 6.2.0` + `Isaac Lab 3.0.0`)

```bash
# 1. Create and activate a dedicated Python 3.12 Conda environment for simulation
conda create -n max-isaac python=3.12 -y
conda activate max-isaac

# 2. Install Isaac Lab 3.0.0, Isaac Sim 6.2.0.0, and PyTorch 2.11 (CUDA 13.0) from NVIDIA PyPI
uv pip install "isaaclab[isaacsim,mimic]==3.0.0" \
  --overrides https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt \
  --extra-index-url https://pypi.nvidia.com \
  --torch-backend cu130 \
  --index-strategy unsafe-best-match
```

#### Verify Step 4.1

```bash
# Confirm Isaac Sim, Isaac Lab, and CUDA-enabled PyTorch versions
python -c "import importlib.metadata as m, torch; print('Isaac Sim:', m.version('isaacsim'), '| Isaac Lab:', m.version('isaaclab'), '| Torch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
```

Expected output:

```text
Isaac Sim: 6.2.0.0 | Isaac Lab: 3.0.0 | Torch: 2.11.0+cu130 | CUDA available: True
```

---

### Step 4.2: Compile & Install `cuRobo` into `max-isaac`

```bash
# 1. Point ISAAC_PYTHON to the active max-isaac interpreter
conda activate max-isaac
export ISAAC_PYTHON="$(which python)"

# 2. Clone pinned cuRobo commit and apply the CUDA 13 compatibility patch
git clone https://github.com/NVlabs/curobo.git third_party/curobo
git -C third_party/curobo checkout ebb71702f3f70e767f40fd8e050674af0288abe8
git -C third_party/curobo apply --unidiff-zero "$PWD/configs/collectors/curobo/curobo-cuda13.patch"
git -C third_party/curobo add -u && git -C third_party/curobo commit -m "Fix scalar lerp for CUDA 13"

# 3. Install locked Python build dependencies
"$ISAAC_PYTHON" -m pip install -r configs/collectors/curobo/curobo-requirements.lock.txt

# 4. Auto-detect your GPU compute capability (e.g. 8.6=3090, 8.9=4090, 9.0=H100) and compile CUDA kernels
#    Override CUDA_HOME=/path/to/cuda if your server stores nvcc outside /usr/local/cuda
CUDA_ARCH="$("$ISAAC_PYTHON" -c 'import torch; m, n = torch.cuda.get_device_capability(0); print(f"{m}.{n}")')"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" MAX_JOBS=4 \
  "$ISAAC_PYTHON" -m pip install --editable third_party/curobo --no-build-isolation --no-deps
```

#### Verify Step 4.2

```bash
# Confirm cuRobo MotionGen and compiled C++/CUDA kinematics extensions load on GPU
"$ISAAC_PYTHON" -c "from curobo.wrap.reacher.motion_gen import MotionGen; from curobo.curobolib import kinematics; print('cuRobo MotionGen & CUDA kinematics extension loaded OK!')"
```

Expected output:

```text
cuRobo MotionGen & CUDA kinematics extension loaded OK!
```

---

### Step 4.3: Build `.venv` (`LeRobot v0.6.1` + `SmolVLA`) & Verify End-to-End Setup

```bash
# 1. Exit Conda so uv creates an isolated .venv at the repository root
conda deactivate

# 2. Clone LeRobot v0.6.1 and sync all locked training/inference packages from uv.lock
git clone --branch v0.6.1 --single-branch https://github.com/huggingface/lerobot.git third_party/lerobot
uv sync --frozen --python 3.12

# 3. Export runtime variables (auto-resolves Miniforge / Miniconda / Anaconda base path)
export ISAAC_PYTHON="$(conda info --base)/envs/max-isaac/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES
export HEADLESS=1
```

#### Verify Step 4.3 (Learning Stack + Full Simulation Smoke Test)

```bash
# 1. Check .venv PyTorch, LeRobot, TorchCodec, SmolVLA, and visible GPU count
.venv/bin/python -c "import torch, lerobot, torchcodec, accelerate; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print('LeRobot:', lerobot.__version__, '| Torch:', torch.__version__, '| SmolVLAPolicy:', SmolVLAPolicy.__name__, '| GPUs:', torch.cuda.device_count())"

# 2. Run a 1-episode simulation + cuRobo smoke test (first launch caches the UR5e USD asset locally)
./scripts/02a_collect_script.sh single /tmp/smoke_red_right.hdf5 --case red-right
rm -f /tmp/smoke_red_right.hdf5
```

Expected output (GPU count reflects your machine; the smoke test finishes with `"success": true`):

```text
LeRobot: 0.6.1 | Torch: 2.11.0+cu128 | SmolVLAPolicy: SmolVLAPolicy | GPUs: 2
...
{"operation": "collect_script", ..., "success": true}
```

---

## 5. Reproducing the `"Put the red cube into the right tray."` Pipeline

### Prebuilt Hugging Face Artifacts (`Dataset Splits` & `Best Model`)

Want to inspect the demonstrations in your browser or evaluate the trained checkpoint directly without re-collecting data or training? Both the verified LeRobot v3.0 dataset and best SmolVLA checkpoint are hosted on Hugging Face:

- **Dataset (`144` episodes, `797 MB`)**: [`maxlium/isaac-vla-lab-red-right`](https://huggingface.co/datasets/maxlium/isaac-vla-lab-red-right) &nbsp;|&nbsp; [🎥 Open in LeRobot Online Visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset?path=maxlium/isaac-vla-lab-red-right)
- **Best Checkpoint (`step 20,000`, `88.9%` closed-loop)**: [`maxlium/smolvla-isaac-vla-lab-red-right`](https://huggingface.co/maxlium/smolvla-isaac-vla-lab-red-right)

#### How `train` / `validation` / `test` Splits Are Organized

All three splits come from the same zero-overlap `15 × 15` stratified red-cube grid (`layouts.json`, seed `42019`):

| Split | Location in Hugging Face Dataset | Episodes / Layouts | Frames | Purpose & Notes |
| :--- | :--- | :---: | :---: | :--- |
| **`train`** | `episodes 0:120` (`meta/info.json` `"train": "0:120"`) | `120` demos | `37,310` | Policy training (`meta/stats.json` is computed **strictly** from these 120 episodes) |
| **`validation`** | `episodes 120:144` (`meta/info.json` `"validation": "120:144"`) | `24` demos | `7,460` | Offline `eval_loss` model selection (pass `--dataset.eval_split=0.1632` in `lerobot-train` to match exactly) |
| **`test`** *(Frozen)* | `layouts.json` (`"split": "test"` entries) | `36` layouts | `0` *(no demos)* | Held-out unseen red-cube XY positions for closed-loop physical rollout evaluation only |

```bash
# Quickstart: skip collection & training and evaluate the published best model directly
.venv/bin/hf download maxlium/isaac-vla-lab-red-right layouts.json \
  --repo-type dataset --local-dir datasets/hf-red-right
.venv/bin/hf download maxlium/smolvla-isaac-vla-lab-red-right \
  --local-dir outputs/hf-smolvla-red-right

OMNI_KIT_ACCEPT_EULA=YES ./scripts/05_eval_policy.sh \
  --test-manifest datasets/hf-red-right/layouts.json \
  --checkpoint outputs/hf-smolvla-red-right \
  --output outputs/eval-hf-red-right \
  --execute-chunk-steps 5 --policy-gpu 0 --simulation-gpu 0
```

---

### Full From-Scratch Reproduction (`Stage 1` → `Stage 5`)

Every stage launcher in `scripts/` (`01_*.sh` – `05_*.sh`) automatically locates `.venv` and `max-isaac`, so **every command block below runs directly in a brand-new terminal** without colliding with existing `red-right-script-v1` artifacts *(single-GPU servers: change `--gpus 0,1` to `--gpus 0` and `--policy-gpu 1` to `--policy-gpu 0`)*.

### Stage 1: Generate Stratified Disjoint Spatial Splits (`01_make_manifest.sh`)

Constructs a `15 × 15` (`225`-point) red-cube XY grid around `(-0.14, 0.00) m`, partitions points into `3 × 3` spatial regions, and round-robins across regions to produce **120 `train`**, **24 `validation`**, and **36 frozen `test`** layouts with **zero coordinate overlap**:

```bash
# Generate disjoint train (120) / validation (24) / frozen test (36) layouts
# (Tip: use --train 1 --validation 1 --test 1 for a fast ~2-minute end-to-end smoke test)
./scripts/01_make_manifest.sh datasets/red-right-repro/layouts.json \
  --task red_right \
  --train 120 --validation 24 --test 36 --seed 42019
```

### Stage 2A: Collect Collision-Free Expert Demonstrations (`02a_collect_script.sh`)

Derives a live URDF + swept gripper collision spheres directly from the USD stage, plans global collision-free approaches/transports via **cuRobo**, executes vertical grasp/release motions via damped least-squares (DLS) IK, and records native `.hdf5` episodes *(the 36 `test` layouts are strictly skipped—no expert trajectories are ever generated for `test`)*:

```bash
# Option A: Quick single-episode smoke collection (~40 s)
OMNI_KIT_ACCEPT_EULA=YES ./scripts/02a_collect_script.sh single \
  outputs/red-right-repro/single_demo.hdf5 --case red-right

# Option B: Parallel 2-GPU batch collection across all train + validation layouts in layouts.json
OMNI_KIT_ACCEPT_EULA=YES ./scripts/02a_collect_script.sh batch \
  --manifest datasets/red-right-repro/layouts.json \
  --output datasets/red-right-repro \
  --records outputs/red-right-repro/collection \
  --gpus 0,1
```

### Stage 2E: Deterministic Open-Loop Replay Verification (`02e_replay_demo.sh`)

Restores the recorded `initial_state` PhysX snapshot and replays the saved 7D `actions` **without** invoking `cuRobo` or the expert (`planner_invoked = False`), asserting `< 0.15 rad` joint drift, `< 3 cm` object/TCP drift (actual `< 0.03 mm`), and `>= 10` stable steps in the right tray:

```bash
# 1. Headless physics determinism & placement verification
OMNI_KIT_ACCEPT_EULA=YES ./scripts/02e_replay_demo.sh \
  outputs/red-right-repro/single_demo.hdf5

# 2. Interactive 10 Hz 3D GUI playback in Isaac Sim (requires a desktop display)
OMNI_KIT_ACCEPT_EULA=YES HEADLESS=0 ./scripts/02e_replay_demo.sh \
  outputs/red-right-repro/single_demo.hdf5 --view front
```

### Stage 3: Audit & Export to LeRobot v3 Dataset (`03_convert_lerobot.sh`)

Audits native `.hdf5` episodes for split isolation, pairs pre-action observation `o[t]` with `a[t]` (`t = 0 .. T-1`), encodes `front` and `wrist` RGB streams with **H.264 (`crf=18`, keyframe interval `g=2`, `preset="fast"`)** for fast random DataLoader access, and verifies decoded RGB MAE `< 5 / 255`:

```bash
# Audit raw HDF5 recordings and export H.264 LeRobot v3 train/ & validation/ datasets
./scripts/03_convert_lerobot.sh \
  --raw datasets/red-right-repro/raw \
  --output datasets/red-right-repro/lerobot
```

### Stage 4: Leak-Free Workspace Preparation & SmolVLA Fine-Tuning (`04_train_smolvla.sh`)

Merges `train` + `validation` views without re-encoding MP4 shards, locks `stats.json` strictly to **training-only** normalization statistics (zero validation distribution leakage), solves the exact holdout `eval_split`, freezes the vision encoder, and fine-tunes the SmolVLA action expert + state projection in **BF16**, automatically symlinking `checkpoints/best` to the lowest `eval_loss` checkpoint:

```bash
# 1. Build leak-free workspace and initialize SmolVLA (--download caches base weights on first run)
./scripts/04_train_smolvla.sh prepare --download \
  --dataset datasets/red-right-repro/lerobot \
  --workspace outputs/red-right-repro/training/prepared_workspace

# 2. Preview the formatted multi-line Accelerate + lerobot_train command
./scripts/04_train_smolvla.sh command \
  --workspace outputs/red-right-repro/training/prepared_workspace \
  --output outputs/red-right-repro/training/smolvla_run --gpus 0,1

# 3. Launch 2-GPU BF16 SmolVLA fine-tuning (20,000 steps, ~72.5 min on 2x RTX 4090)
./scripts/04_train_smolvla.sh run \
  --workspace outputs/red-right-repro/training/prepared_workspace \
  --output outputs/red-right-repro/training/smolvla_run --gpus 0,1
```

### Stage 5: Dual-Process Closed-Loop Evaluation (`05_eval_policy.sh`)

Evaluates `checkpoints/best/pretrained_model` on GPU `1` against the live Isaac Lab physics worker on GPU `0` across unseen frozen `test` layouts (`execute_chunk_steps = 5`, `450`-step timeout, `10 fps` side-by-side MP4 video recording; append `--view front` to open a live 3D GUI viewport, or `--limit 1` to test a single layout):

```bash
# Closed-loop rollout on frozen test layouts (uses the newly trained checkpoint from Stage 4)
OMNI_KIT_ACCEPT_EULA=YES ./scripts/05_eval_policy.sh \
  --test-manifest datasets/red-right-repro/layouts.json \
  --checkpoint outputs/red-right-repro/training/smolvla_run/checkpoints/best/pretrained_model \
  --output outputs/red-right-repro/evaluation/closed_loop_eval \
  --execute-chunk-steps 5 \
  --policy-gpu 1 --simulation-gpu 0
```

---

## 6. Quantitative Results & Analysis (`red-right-script-v1`)

<p align="center">
  <img src="docs/assets/spatial_splits_and_training.png" alt="Workspace geometry, stratified 15x15 splits, and SmolVLA training/evaluation results" width="980" />
</p>

### Stage-by-Stage Benchmark Summary

| Pipeline Stage | Metric | Verified Result |
| :--- | :--- | :--- |
| **01 Spatial Manifest** | Grid geometry & split counts (`seed=42019`) | `15 × 15` (`7.14 mm` spacing) → `120` train / `24` val / `36` test (`0` overlap) |
| **02A Expert Collection** | Collection yield & episode length | **144 / 144 (`100%`)**, `309–316` steps (median `310`, `31.0 s`) |
| **02A Physical Hygiene** | Max settled XY drift / forbidden contact | `0.00013 mm` (`1.25e-7 m`) / **`0.0 N`** across all 144 episodes |
| **03 LeRobot v3 Export** | Storage compression & H.264 fidelity | `13.78 GB` HDF5 → **`797.2 MB`** LeRobot (**17.3× smaller**, max RGB MAE `1.40 / 255`) |
| **04 SmolVLA Training** | `20,000` steps (`2 × RTX 4090`, BF16, batch `32`) | `72.5 min` wall-clock; `eval_loss`: `0.0845` (2k) → **`0.0142`** (20k, `best`) |
| **05 Closed-Loop Eval** | **Frozen Unseen Test Success (`N = 36`)** | **32 / 36 (`88.9%`)** physical placement success |
| **05 Closed-Loop Eval** | Mean policy chunk inference latency (`GPU 1`) | **`0.229 s`** per 5-step (`0.5 s`) execution window (~2.2× faster than real time) |

### Failure Mode Breakdown Across the 36 Unseen Test Layouts

| Outcome Category | Count | Episodes | Physical Behavior |
| :--- | :---: | :--- | :--- |
| **Task Success (`task_success`)** | **32** (`88.9%`) | `test-red-001` .. `036` (32 cases) | Clean grasp, collision-free transport, release, retreat `>= 10 cm`, and `>= 10` stable steps inside right tray |
| **Step-Limit Timeout (`step_limit`)** | **2** (`5.6%`) | `test-red-005`, `test-red-014` | Slight grasp slip / re-approach hesitation reaching the `450`-step (`45 s`) horizon without unsafe contact |
| **Joint-Offset Guard (`model_action_rejected`)** | **2** (`5.6%`) | `test-red-012`, `test-red-032` | Single-step predicted target jump exceeded the strict `0.15 rad` per-step safety clamp |
| **Forbidden Collisions / Distractor Disturbance** | **0** (`0.0%`) | — | Zero arm/hand table impacts and zero disturbance to green/blue cubes |

---

## 7. Repository Layout & Interactive VS Code Debugging

```text
isaac-vla-lab/
├── configs/
│   ├── env/color_tray_sorting.json    # Tabletop, cubes, trays, dual cameras & physical thresholds
│   ├── tasks/red_right.json           # Task spec: "Put the red cube into the right tray."
│   ├── collectors/                    # Scripted planner config & cuRobo CUDA 13 patch/lockfile
│   ├── train/smolvla.json             # Pinned SmolVLA/SmolVLM2 revisions, chunk=50/exec=5 & hyperparams
│   └── eval/                          # Closed-loop rollout limits (eval.json & eval_debug.json)
├── scripts/                           # Standalone stage shell launchers (01 -> 05) + cli/ Python entrypoints
├── src/isaac_vla_lab/
│   ├── utils/                         # Atomic JSON I/O, SHA-256 digests & dual-env subprocess helpers
│   ├── envs/                          # UR5e+Robotiq articulation, dual cameras, state I/O & HDF5 recorder
│   ├── tasks/                         # Pluggable BaseTask registry + color_tray_sorting implementation
│   ├── planning/                      # Live USD->URDF derivation, swept gripper spheres, cuRobo & DLS IK
│   ├── collectors/                    # SafetyMonitor, scripted cuRobo expert & deterministic HDF5 replay
│   ├── datasets/                      # Stratified grid manifest builder & LeRobot v3 H.264 converter
│   └── policies/                      # Leak-free SmolVLA workspace/trainer & dual-process IPC evaluator
├── .vscode/launch.json                # 7 ordered one-click Debug configurations (01 -> 05)
└── docs/
    ├── assets/                        # Rollout GIF/MP4, dual-camera filmstrip & benchmark plots
    ├── setup.md                       # Detailed environment setup & CUDA 13 build notes
    ├── architecture_and_data.md       # Coordinate frames, HDF5/LeRobot contract & BaseTask extensibility
    ├── vscode_debugging.md            # Step-by-step VS Code breakpoint learning guide
    └── benchmark_results.md           # Full provenance hashes for red-right-script-v1
```

### Step-by-Step Learning via VS Code Debugger

Open the repository in VS Code (`Ctrl+Shift+D`) to step interactively through the entire pipeline on a minimal 2-episode sandbox using [.vscode/launch.json](.vscode/launch.json) and [docs/vscode_debugging.md](docs/vscode_debugging.md):

1. `01 Manifest | Generate 1 Train + 1 Val + 1 Test (red_right)`
2. `02a Collect (Scripted) | 2 Episodes via Script + cuRobo`
3. `02b Replay | Verify Recorded Native HDF5 Episode`
4. `03 Convert | Native HDF5 -> LeRobot v3 Dataset`
5. `04a/b/c Train | Prepare Workspace, Inspect Command & Step Official LeRobot Trainer`
6. `05 Eval | Closed-Loop SmolVLA Rollout on 1 Frozen Test Case`
