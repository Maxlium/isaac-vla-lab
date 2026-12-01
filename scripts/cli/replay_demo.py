#!/usr/bin/env python3
"""Deterministically replay a native HDF5 demonstration and verify trajectory & placement fidelity.

Examples:
    # Headless verification:
    ./scripts/02e_replay_demo.sh datasets/red-right-script-v1/raw/train-red-001-red-right.hdf5

    # Interactive GUI playback from wrist camera:
    HEADLESS=0 ./scripts/02e_replay_demo.sh datasets/example_script.hdf5 --view wrist
"""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    """Replay a saved HDF5 trajectory (auto-delegating to $ISAAC_PYTHON if launched from .venv)."""
    if find_spec("isaaclab") is None:
        from isaac_vla_lab.utils.runtime import build_simulation_env, get_isaac_python

        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        headless = os.environ.get("HEADLESS", "1") != "0"
        sim_env = build_simulation_env(gpu=gpu, headless=headless)
        cmd = [str(get_isaac_python()), "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
        sys.exit(subprocess.run(cmd, env=sim_env).returncode)

    from isaaclab.app import add_launcher_args
    from isaac_vla_lab.collectors.replay import replay_recorded_episode

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", type=Path, help="Recorded native .hdf5 episode to replay.")
    parser.add_argument("--view", choices=["front", "wrist"], default="front")
    parser.add_argument("--report", type=Path, help="Optional JSON verification report path.")
    add_launcher_args(parser)
    default_viz = "kit" if os.environ.get("HEADLESS", "1") == "0" else "none"
    parser.set_defaults(device="cpu", visualizer=default_viz)

    args = parser.parse_args()
    if args.report and args.report.resolve() == args.dataset.resolve():
        parser.error("--report must differ from dataset .hdf5 path.")
    replay_recorded_episode(args)


if __name__ == "__main__":
    main()
