#!/usr/bin/env python3
"""Stage 1: Generate disjoint train / validation / test initial-state layout manifests.

Examples:
    # Starter single-instruction task ('Put the red cube into the right tray.'):
    ./scripts/01_make_manifest.sh datasets/red-right-demo/layouts.json --task red_right

    # Full 6-instruction sorting benchmark ({red,green,blue} x {left,right}):
    ./scripts/01_make_manifest.sh datasets/sorting-6tasks/layouts.json --task sorting_6tasks
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from isaac_vla_lab.datasets.manifest import generate_manifest_file, resolve_task_config


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for manifest generation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "output",
        type=Path,
        help="Destination path for the generated layouts.json manifest.",
    )
    parser.add_argument(
        "--task",
        default="red_right",
        help="Task preset ('red_right', 'sorting_6tasks') or path to configs/tasks/<name>.json.",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=ROOT / "configs" / "env" / "color_tray_sorting.json",
        help="Scene configuration JSON path.",
    )
    parser.add_argument("--train", type=int, help="Override number of training layouts.")
    parser.add_argument("--validation", type=int, help="Override number of validation layouts.")
    parser.add_argument("--test", type=int, help="Override number of frozen test layouts.")
    parser.add_argument("--seed", type=int, help="Override RNG seed from task config.")
    parser.add_argument(
        "--grid-side",
        type=int,
        help="Override grid side N (N >= 3) when task uses 'stratified_red_grid'.",
    )
    parser.add_argument(
        "--min-separation",
        type=float,
        help="Override minimum 6D L2 distance (m) when task uses 'color_permutations'.",
    )
    parser.add_argument(
        "--avoid",
        type=Path,
        action="append",
        default=[],
        help="Existing manifest JSON path whose layouts must be excluded (repeatable).",
    )
    return parser


def main() -> None:
    """Parse CLI arguments and write the disjoint layout manifest."""
    args = build_parser().parse_args()
    _, task_cfg = resolve_task_config(args.task)

    if args.grid_side is not None:
        task_cfg["grid_side"] = args.grid_side
    if args.min_separation is not None:
        task_cfg["minimum_separation_m"] = args.min_separation

    split_overrides = {
        k: getattr(args, k)
        for k in ("train", "validation", "test")
        if getattr(args, k) is not None
    }
    generate_manifest_file(
        output_path=args.output,
        scene_path=args.scene,
        task_cfg=task_cfg,
        split_counts=split_overrides or None,
        seed=args.seed,
        avoid_manifests=args.avoid,
    )


if __name__ == "__main__":
    main()
