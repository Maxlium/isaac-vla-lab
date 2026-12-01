#!/usr/bin/env python3
"""Stage 2A: Collect demonstrations using the Scripted Expert + cuRobo motion planner.

Modes:
    single -> Collect one HDF5 episode directly inside ISAAC_PYTHON (ideal for smoke tests & debug)
    batch  -> Dispatch bounded multi-GPU ISAAC_PYTHON workers across a frozen layouts.json manifest

Examples:
    # Collect a single 'red-right' demonstration:
    ./scripts/02a_collect_script.sh single datasets/example_script.hdf5 --case red-right

    # Collect a full dataset from a manifest across GPUs 0 and 1:
    ./scripts/02a_collect_script.sh batch --manifest datasets/red-right-demo/layouts.json \
        --output datasets/red-right-demo --gpus 0,1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SCENE = ROOT / "configs" / "env" / "color_tray_sorting.json"
DEFAULT_CONFIG = ROOT / "configs" / "collectors" / "script.json"


def _run_single(argv: list[str]) -> None:
    """Parse ``single`` mode options (including Isaac Lab launcher flags) and run in-process."""
    from isaaclab.app import add_launcher_args
    from isaac_vla_lab.collectors.scripted import collect_scripted_episode

    parser = argparse.ArgumentParser(prog="collect_script.py single", description=__doc__)
    parser.add_argument("dataset", type=Path, help="Output .hdf5 file path.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", default="red-right", help="Instruction key (e.g., 'red-right').")
    parser.add_argument("--layout", default="red-green-blue")
    parser.add_argument("--red-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--layout-json", help="Serialized manifest layout JSON override.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group", help="Initial-condition group ID.")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--view", choices=["front", "wrist"], default="front")
    parser.add_argument("--report", type=Path)
    add_launcher_args(parser)

    # Default to CPU PhysX + no extra visualizer when invoked interactively.
    parser.set_defaults(device="cpu", viz="none")
    args = parser.parse_args(argv)
    if args.report and args.report.resolve() == args.dataset.resolve():
        parser.error("--report path must differ from dataset .hdf5 path.")
    collect_scripted_episode(args)


def _run_batch(argv: list[str]) -> None:
    """Parse ``batch`` mode options and schedule multi-GPU workers."""
    from isaac_vla_lab.collectors.batch_runner import run_batch_collection

    parser = argparse.ArgumentParser(prog="collect_script.py batch", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Input layouts.json manifest.")
    parser.add_argument("--output", type=Path, required=True, help="Output dataset root (writes raw/).")
    parser.add_argument("--records", type=Path, help="Directory for per-episode JSON reports.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g., '0' or '0,1').")
    parser.add_argument("--timeout", type=float, default=600.0, help="Seconds per episode worker.")
    parser.add_argument("--limit", type=int, help="Max new episodes to collect in this run.")
    parser.add_argument("--keep-going", action="store_true", help="Continue remaining cases on error.")
    args = parser.parse_args(argv)
    run_batch_collection("script", Path(__file__).resolve(), args)


def main() -> None:
    """Dispatch between ``single`` and ``batch`` scripted collection."""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nUsage: collect_script.py {single|batch} [options] (pass --help after mode)")
        sys.exit(0)

    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "single":
        _run_single(rest)
    elif mode == "batch":
        _run_batch(rest)
    else:
        sys.exit(f"Unknown mode {mode!r}. Expected 'single' or 'batch'.")


if __name__ == "__main__":
    main()
