#!/usr/bin/env python3
"""Stage 3: Validate native HDF5 demonstrations and export LeRobot v3 train/validation datasets.

Examples:
    # Read-only audit of raw HDF5 recordings:
    ./scripts/03_convert_lerobot.sh --raw datasets/red-right-script-v1/raw --audit-only

    # Export verified LeRobot v3 dataset (10 fps H.264):
    ./scripts/03_convert_lerobot.sh --raw datasets/red-right-demo/raw --output datasets/red-right-demo/lerobot
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from isaac_vla_lab.datasets.lerobot_converter import convert_hdf5_directory_to_lerobot


def main() -> None:
    """Parse CLI arguments and audit or convert native HDF5 episodes."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="Directory containing completed native '*.hdf5' episodes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New destination directory to populate with train/ and validation/ splits.",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Validate native HDF5 contracts and split isolation without writing output.",
    )
    args = parser.parse_args()
    convert_hdf5_directory_to_lerobot(
        raw_dir=args.raw, output_dir=args.output, audit_only=args.audit_only
    )


if __name__ == "__main__":
    main()
