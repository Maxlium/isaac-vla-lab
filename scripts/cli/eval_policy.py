#!/usr/bin/env python3
"""Stage 5: Closed-loop dual-process SmolVLA policy evaluation in Isaac Lab.

Examples:
    # Evaluate on frozen test layouts from a manifest:
    ./scripts/05_eval_policy.sh \
        --test-manifest datasets/red-right-script-v1/layouts.json \
        --checkpoint outputs/red-right-script-v1/training/smolvla_120ep_20k_steps/checkpoints/best/pretrained_model \
        --output outputs/red-right-script-v1/evaluation/smolvla_120ep_36test_chunk5 \
        --policy-gpu 1 --simulation-gpu 0

    # Evaluate on a single test case:
    ./scripts/05_eval_policy.sh \
        --test-manifest datasets/red-right-script-v1/layouts.json \
        --episode test-red-001-red-right --limit 1 \
        --checkpoint outputs/red-right-script-v1/training/smolvla_120ep_20k_steps/checkpoints/best/pretrained_model \
        --output outputs/eval-single --policy-gpu 1 --simulation-gpu 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from isaac_vla_lab.policies.evaluator import run_closed_loop_evaluation


def main() -> None:
    """Parse CLI options and run closed-loop SmolVLA evaluation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to SmolVLA pretrained_model directory.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--test-manifest",
        type=Path,
        help="Frozen layouts.json manifest (evaluates 'test' split without expert demos).",
    )
    source.add_argument(
        "--dataset",
        type=Path,
        help="Converted LeRobot dataset root (restores initial_state from provenance).",
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=ROOT / "configs" / "env" / "color_tray_sorting.json",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "eval" / "eval.json",
    )
    parser.add_argument("--output", type=Path, required=True, help="New evaluation output directory.")
    parser.add_argument("--split", choices=["train", "validation", "test"])
    parser.add_argument(
        "--episode",
        action="append",
        help="Specific case ID to evaluate (repeatable).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of cases (default: all in --test-manifest, or 6 from --dataset).",
    )
    parser.add_argument(
        "--execute-chunk-steps",
        type=int,
        help="Override number of predicted steps executed per closed-loop query.",
    )
    parser.add_argument("--policy-gpu", default="0", help="GPU ID for SmolVLA inference process.")
    parser.add_argument("--simulation-gpu", default="0", help="GPU ID for Isaac Lab rendering.")
    parser.add_argument("--view", choices=["none", "front", "wrist"], default="none")
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Save initial/final PNG keyframes instead of encoding 10 fps MP4 video.",
    )
    args = parser.parse_args()

    args.split = args.split or ("test" if args.test_manifest else "validation")
    if (args.split == "test") != bool(args.test_manifest):
        parser.error("--test-manifest must be paired exclusively with the 'test' split.")
    if (args.limit is not None and args.limit < 1) or (
        args.execute_chunk_steps is not None and args.execute_chunk_steps < 1
    ):
        parser.error("--limit and --execute-chunk-steps must be positive integers.")

    run_closed_loop_evaluation(args)


if __name__ == "__main__":
    main()
