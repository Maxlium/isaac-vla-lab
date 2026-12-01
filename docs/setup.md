# Environment Setup

Isaac VLA Lab isolates **physics simulation & motion planning** (`$ISAAC_PYTHON`, `max-isaac`) from **dataset conversion & VLA policy learning** (`.venv/bin/python`) so Omniverse Kit / PhysX dependencies never conflict with HuggingFace / PyTorch training stacks.

> **Server Compatibility**: Commands below auto-detect your Conda installation root and GPU compute capability (`RTX 3090 / 4090 / A100 / H100`). Single-GPU machines (`1 × 24 GB+ VRAM`) are supported—pass `--gpus 0` during collection/training and `--policy-gpu 0 --simulation-gpu 0` during evaluation.

## Prerequisites

- **OS & Hardware**: Ubuntu 22.04 / 24.04 x86_64, NVIDIA RTX GPU, NVIDIA driver `>= 580.65`
- **Host Tooling**: [Conda / Miniforge](https://github.com/conda-forge/miniforge), [uv](https://docs.astral.sh/uv/getting-started/installation/), [CUDA Toolkit `13.x`](https://developer.nvidia.com/cuda-downloads) (`nvcc`), `cmake`, `build-essential`, `ffmpeg`, and `fonts-dejavu-core`

```bash
# 1. Install host build & video utilities (skip if on a shared server where cmake & ffmpeg already exist)
sudo apt update && sudo apt install -y git cmake build-essential ffmpeg fonts-dejavu-core

# 2. Install uv (fast Python package & environment manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || true
```

---

## 1. Simulation Environment (`max-isaac`: Isaac Sim `6.2.0` + Isaac Lab `3.0.0`)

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

### Verify Step 1

```bash
# Confirm Isaac Sim, Isaac Lab, and CUDA-enabled PyTorch versions
python -c "import importlib.metadata as m, torch; print('Isaac Sim:', m.version('isaacsim'), '| Isaac Lab:', m.version('isaaclab'), '| Torch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
# Expected: Isaac Sim: 6.2.0.0 | Isaac Lab: 3.0.0 | Torch: 2.11.0+cu130 | CUDA available: True
```

---

## 2. cuRobo in the Simulation Environment (`max-isaac`)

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

# 4. Auto-detect GPU compute capability (e.g. 8.6=3090, 8.9=4090, 9.0=H100) and compile CUDA kernels
#    Override CUDA_HOME=/path/to/cuda if your server stores nvcc outside /usr/local/cuda
CUDA_ARCH="$("$ISAAC_PYTHON" -c 'import torch; m, n = torch.cuda.get_device_capability(0); print(f"{m}.{n}")')"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" TORCH_CUDA_ARCH_LIST="$CUDA_ARCH" MAX_JOBS=4 \
  "$ISAAC_PYTHON" -m pip install --editable third_party/curobo --no-build-isolation --no-deps
```

### Verify Step 2

```bash
# Confirm cuRobo MotionGen and compiled C++/CUDA kinematics extensions load on GPU
"$ISAAC_PYTHON" -c "from curobo.wrap.reacher.motion_gen import MotionGen; from curobo.curobolib import kinematics; print('cuRobo MotionGen & CUDA kinematics extension loaded OK!')"
# Expected: cuRobo MotionGen & CUDA kinematics extension loaded OK!
```

---

## 3. Learning Environment (`.venv` via `uv`) & End-to-End Verification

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

- Running `./scripts/04_train_smolvla.sh prepare --download ...` (or `DOWNLOAD_BASE=1 ./scripts/04_train_smolvla.sh`) once caches the pinned [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base/tree/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6) weights and [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad) tokenizer files under `.cache/huggingface` so subsequent runs execute completely offline (`HF_HUB_OFFLINE=1`).

### Verify Step 3

```bash
# 1. Check .venv PyTorch, LeRobot, TorchCodec, SmolVLA, and visible GPU count
.venv/bin/python -c "import torch, lerobot, torchcodec, accelerate; from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy; print('LeRobot:', lerobot.__version__, '| Torch:', torch.__version__, '| SmolVLAPolicy:', SmolVLAPolicy.__name__, '| GPUs:', torch.cuda.device_count())"

# 2. Run a 1-episode simulation + cuRobo smoke test
./scripts/02a_collect_script.sh single /tmp/smoke_red_right.hdf5 --case red-right
rm -f /tmp/smoke_red_right.hdf5
```
