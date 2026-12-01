#!/usr/bin/env python3
"""Stage 4: Prepare leak-free SmolVLA workspaces and run multi-GPU BF16 fine-tuning.

Operations:
    prepare -> Build leak-free dataset view, compute train-only stats & initialize SmolVLA model
    command -> Print the exact Accelerate + lerobot_train command for inspection
    run     -> Execute multi-GPU BF16 training and symlink checkpoints/best

Examples:
    ./scripts/04_train_smolvla.sh prepare --dataset datasets/red-right-script-v1/lerobot \
        --workspace outputs/red-right-demo/training/prepared_workspace_120ep
    ./scripts/04_train_smolvla.sh run \
        --workspace outputs/red-right-demo/training/prepared_workspace_120ep \
        --output outputs/red-right-demo/training/smolvla_120ep_20k_steps --gpus 0,1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from isaac_vla_lab.policies.smolvla_train import (
    build_accelerate_train_command,
    prepare_training_workspace,
    run_smolvla_training,
)
from isaac_vla_lab.utils.io import LEROBOT_COMMIT, read_json, verify_source_revision


def _format_shell_command(cmd: list[str]) -> str:
    """Format an argument vector into a multi-line, copy-pasteable shell command.

    Args:
        cmd: Sequence of raw CLI tokens produced by ``build_accelerate_train_command``.

    Returns:
        Backslash-continued shell command string with one CLI option per line.
    """
    first_flag = next((i for i, tok in enumerate(cmd) if tok.startswith("--")), len(cmd))
    lines = [" ".join(shlex.quote(tok) for tok in cmd[:first_flag])]

    idx = first_flag
    while idx < len(cmd):
        tok = cmd[idx]
        if (
            tok.startswith("-")
            and "=" not in tok
            and idx + 1 < len(cmd)
            and not cmd[idx + 1].startswith("-")
        ):
            lines.append(f"{shlex.quote(tok)} {shlex.quote(cmd[idx + 1])}")
            idx += 2
        else:
            lines.append(shlex.quote(tok))
            idx += 1

    return " \\\n  ".join(lines)


def main() -> None:
    """Parse CLI arguments and dispatch workspace preparation, command preview, or training."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("operation", choices=["prepare", "command", "run"])
    parser.add_argument(
        "--dataset",
        type=Path,
        help="LeRobot dataset root containing train/ and validation/ (required for 'prepare').",
    )
    parser.add_argument(
        "--train-indices",
        type=Path,
        help="Optional JSON list of 0-based training episode indices for subset experiments.",
    )
    parser.add_argument("--workspace", type=Path, required=True, help="Training workspace path.")
    parser.add_argument(
        "--output",
        type=Path,
        help="Training run output directory (required for 'command' and 'run').",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "train" / "smolvla.json",
        help="SmolVLA training hyperparameters JSON.",
    )
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU IDs (e.g., '0,1').")
    parser.add_argument("--port", type=int, default=29605, help="Local Accelerate rendezvous port.")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch pinned base SmolVLA / SmolVLM2 files into .cache/huggingface if missing.",
    )
    args = parser.parse_args()

    train_cfg = read_json(args.config)
    for positive_key in (
        "steps",
        "batch_size_per_gpu",
        "chunk_size",
        "execute_chunk_steps",
        "eval_interval",
    ):
        if train_cfg[positive_key] < 1:
            parser.error(f"Config '{positive_key}' must be >= 1.")
    if train_cfg["execute_chunk_steps"] > train_cfg["chunk_size"]:
        parser.error("execute_chunk_steps cannot exceed chunk_size.")

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        parser.error("--gpus must specify distinct, non-empty GPU selectors.")
    if args.train_indices and args.operation != "prepare":
        parser.error("--train-indices is only supported during 'prepare'.")

    verify_source_revision("lerobot", LEROBOT_COMMIT)
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.update(
        HF_HUB_OFFLINE="0" if args.download else "1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )

    if args.operation == "prepare":
        if args.dataset is None:
            parser.error("'prepare' requires --dataset.")
        subset = read_json(args.train_indices) if args.train_indices else None
        prepare_training_workspace(
            dataset_root=args.dataset.resolve(),
            workspace_dir=args.workspace.resolve(),
            train_cfg=train_cfg,
            allow_download=args.download,
            train_indices=subset,
        )
    elif args.output is None:
        parser.error("'command' and 'run' require --output.")
    elif args.operation == "command":
        cmd = build_accelerate_train_command(
            args.workspace.resolve(), args.output.resolve(), train_cfg, gpus, args.port
        )
        print(_format_shell_command(cmd))
    else:
        run_smolvla_training(
            args.workspace.resolve(), args.output.resolve(), train_cfg, gpus, args.port
        )


if __name__ == "__main__":
    main()
