#!/usr/bin/env python3
"""Stage 2B: Collect demonstrations using Isaac Lab Mimic (subtask waypoint interpolation).

Modes:
    single -> Generate one Mimic HDF5 episode inside ISAAC_PYTHON from an annotated seed dataset
    batch  -> Dispatch multi-GPU Mimic workers across a frozen layouts.json manifest

Examples:
    ./scripts/02c_collect_mimic.sh single datasets/example_mimic.hdf5 \
        --seed-dataset datasets/seeds.hdf5 --case red-right

    ./scripts/02c_collect_mimic.sh batch --manifest datasets/red-right-demo/layouts.json \
        --seed-dataset datasets/seeds.hdf5 --output datasets/red-right-mimic --gpus 0,1
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DEFAULT_SCENE = ROOT / "configs" / "env" / "color_tray_sorting.json"
DEFAULT_CONFIG = ROOT / "configs" / "collectors" / "mimic.json"


def _run_single(argv: list[str]) -> None:
    """Run single-episode Mimic generation inside ISAAC_PYTHON."""
    from isaaclab.app import add_launcher_args
    from isaac_vla_lab.collectors.mimic import collect_mimic_episode

    parser = argparse.ArgumentParser(prog="collect_mimic.py single", description=__doc__)
    parser.add_argument("dataset", type=Path, help="Output .hdf5 file path.")
    parser.add_argument("--seed-dataset", type=Path, required=True, help="Annotated seed .hdf5.")
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--case", default="red-right")
    parser.add_argument("--layout", default="red-green-blue")
    parser.add_argument("--red-xy", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--layout-json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-offset", type=int, default=0)
    parser.add_argument("--group")
    parser.add_argument("--split", choices=["train", "validation"], default="train")
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--view", choices=["front", "wrist"], default="front")
    parser.add_argument("--report", type=Path)
    add_launcher_args(parser)
    parser.set_defaults(device="cpu", viz="none")

    args = parser.parse_args(argv)
    if args.report and args.report.resolve() == args.dataset.resolve():
        parser.error("--report path must differ from dataset .hdf5 path.")
    collect_mimic_episode(args)


def _run_batch(argv: list[str]) -> None:
    """Run multi-GPU batch Mimic generation."""
    from isaac_vla_lab.collectors.batch_runner import run_batch_collection

    parser = argparse.ArgumentParser(prog="collect_mimic.py batch", description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed-dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args(argv)
    run_batch_collection("mimic", Path(__file__).resolve(), args)


def main() -> None:
    """Dispatch between ``single`` and ``batch`` Mimic collection."""
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__.strip())
        print("\nUsage: collect_mimic.py {single|batch} [options] (pass --help after mode)")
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
