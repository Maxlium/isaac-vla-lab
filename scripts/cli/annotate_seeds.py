#!/usr/bin/env python3
"""Stage 2B-prep: Annotate verified scripted HDF5 demos into Mimic / SkillGen seed datasets.

Example:
    ./scripts/02b_annotate_seeds.sh datasets/seeds.hdf5 --sources datasets/example_script.hdf5
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    """Parse CLI options inside ISAAC_PYTHON and build verified Mimic/SkillGen seeds."""
    from isaaclab.app import add_launcher_args
    from isaac_vla_lab.collectors.seed_annotator import annotate_seed_dataset

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="Destination annotated seed .hdf5 path.")
    parser.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        required=True,
        help="One or more successful scripted .hdf5 files covering target instructions.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "collectors" / "mimic.json",
        help="Subtask boundary & FK validation config JSON.",
    )
    parser.add_argument("--report", type=Path, help="Optional JSON output report path.")
    add_launcher_args(parser)
    parser.set_defaults(device="cpu", viz="none")

    args = parser.parse_args()
    if args.report and args.report.resolve() == args.output.resolve():
        parser.error("--report must differ from output seed .hdf5 path.")
    annotate_seed_dataset(args)


if __name__ == "__main__":
    main()
