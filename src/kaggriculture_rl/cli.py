"""Command-line interface for training, evaluation, checkpoint inspection, and submission export."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from kaggriculture_rl.checkpoints import infer_snapshot_dimensions, load_policy_snapshot
from kaggriculture_rl.config import (
    DEFAULT_EXPANSION_CONFIG,
    ExpansionConfig,
    TrainingConfig,
)
from kaggriculture_rl.evaluation import evaluate_challenger, validate_snapshot_vs_starter
from kaggriculture_rl.submission import export_submission_archive
from kaggriculture_rl.training import HierarchicalTrainer


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/30day_expansion_v2"),
        help="Directory for checkpoints, champions, and arena outputs.",
    )
    parser.add_argument("--num-games", type=int, default=100_000, help="Total target games.")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Do not load latest.pt even if present in --output-dir.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="PyTorch device (e.g. 'cpu', 'cuda', 'cuda:0'). Defaults to CUDA if available.",
    )
    parser.add_argument("--warmup-games", type=int, default=10, help="Worker warm-up game count.")
    parser.add_argument(
        "--grand-start-game",
        type=int,
        default=30,
        help="Zero-based game index when grand-planner training activates.",
    )
    parser.add_argument(
        "--selfplay-interval",
        type=int,
        default=100,
        help="Games between challenger evaluations.",
    )
    parser.add_argument(
        "--selfplay-eval-games",
        type=int,
        default=8,
        help="Number of alternating-seat games in each challenger evaluation.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Games between overwriting checkpoints/latest.pt.",
    )
    parser.add_argument(
        "--min-daily-hands",
        type=int,
        default=DEFAULT_EXPANSION_CONFIG.min_daily_hands,
        help="Minimum daily hired hands enforced by the expansion floor.",
    )
    parser.add_argument(
        "--min-regions",
        type=int,
        default=DEFAULT_EXPANSION_CONFIG.min_regions,
        help="Target unlocked quadrants enforced by the early-game expansion floor.",
    )
    parser.add_argument(
        "--forced-land-last-day",
        type=int,
        default=DEFAULT_EXPANSION_CONFIG.forced_land_last_day,
        help="Last zero-based day on which the land expansion floor may trigger.",
    )


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--challenger",
        type=Path,
        required=True,
        help="Path to the candidate policy snapshot (.pt).",
    )
    parser.add_argument(
        "--champion",
        type=Path,
        default=None,
        help="Optional champion snapshot (.pt). If omitted, runs health check vs. starter.",
    )
    parser.add_argument("--num-games", type=int, default=8, help="Number of evaluation games.")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Use argmax planner decisions instead of stochastic sampling.",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable within-match ArenaAdapter adjustments.",
    )
    parser.add_argument(
        "--worker-epsilon",
        type=float,
        default=0.05,
        help="Worker epsilon-greedy exploration rate during evaluation.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=100.0,
        help="Minimum mean score threshold for starter health checks.",
    )
    parser.add_argument("--device", type=str, default=None, help="PyTorch device override.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write evaluation metrics as JSON.",
    )


def _add_inspect_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a policy snapshot or full training checkpoint (.pt).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit inspection summary as JSON.",
    )


def _add_export_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to a tested policy snapshot (.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("submission.tar.gz"),
        help="Destination .tar.gz submission archive path.",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Configure exported submission agent to use deterministic planner inference.",
    )
    parser.add_argument(
        "--no-adaptive",
        action="store_true",
        help="Disable ArenaAdapter in the exported submission agent.",
    )
    parser.add_argument(
        "--worker-epsilon",
        type=float,
        default=0.05,
        help="Worker exploration epsilon in the exported submission agent.",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the root CLI argument parser with all subcommands."""
    parser = argparse.ArgumentParser(
        prog="kaggriculture-rl",
        description=(
            "Train, evaluate, inspect, and export Hierarchical RL agents for Kaggriculture."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logging verbosity level.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run the hierarchical RL training loop.")
    _add_train_args(train_parser)

    eval_parser = subparsers.add_parser(
        "eval", help="Evaluate a snapshot against starter or head-to-head against a champion."
    )
    _add_eval_args(eval_parser)

    inspect_parser = subparsers.add_parser(
        "inspect", help="Inspect a saved snapshot or training checkpoint."
    )
    _add_inspect_args(inspect_parser)

    export_parser = subparsers.add_parser(
        "export", help="Build a self-contained Kaggle submission.tar.gz archive."
    )
    _add_export_args(export_parser)

    return parser


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    """Summarize metadata, inferred dimensions, parameter counts, and finiteness of a `.pt` file."""
    data: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    is_training_ckpt = "target_worker" in data and "worker_opt" in data
    kind = "training_checkpoint" if is_training_ckpt else "policy_snapshot"

    dims = infer_snapshot_dimensions(data)  # type: ignore[arg-type]
    module_stats: dict[str, dict[str, Any]] = {}
    all_finite = True

    for module_name in ("spatial_net", "planners", "grand_planner", "worker"):
        state_dict = data.get(module_name)
        if not isinstance(state_dict, dict):
            continue
        param_count = 0
        finite = True
        for tensor in state_dict.values():
            if isinstance(tensor, torch.Tensor):
                param_count += tensor.numel()
                if not bool(torch.isfinite(tensor).all().item()):
                    finite = False
        all_finite = all_finite and finite
        module_stats[module_name] = {
            "tensors": len(state_dict),
            "parameters": param_count,
            "all_finite": finite,
        }

    return {
        "path": str(path),
        "kind": kind,
        "game": data.get("game"),
        "global_step": data.get("global_step"),
        "champion_game": data.get("champion_game"),
        "score_history_len": len(data.get("score_history", []))
        if isinstance(data.get("score_history"), list)
        else None,
        "dimensions": {
            "planner_state_dim": dims.planner_state_dim,
            "grand_state_dim": dims.grand_state_dim,
            "context_dim": dims.context_dim,
            "tile_dim": dims.tile_dim,
            "spatial_channels": dims.spatial_channels,
            "spatial_embed_dim": dims.spatial_embed_dim,
            "planner_hidden_dim": dims.planner_hidden_dim,
            "grand_hidden_dim": dims.grand_hidden_dim,
            "worker_d_model": dims.worker_d_model,
        },
        "modules": module_stats,
        "all_finite": all_finite,
    }


def _cmd_train(args: argparse.Namespace) -> int:
    expansion = ExpansionConfig(
        min_daily_hands=args.min_daily_hands,
        min_regions=args.min_regions,
        forced_land_last_day=args.forced_land_last_day,
    )
    config = TrainingConfig(
        output_dir=args.output_dir,
        num_games=args.num_games,
        resume_training=not args.no_resume,
        seed=args.seed,
        device=args.device,
        worker_warmup_games=args.warmup_games,
        grand_start_game=args.grand_start_game,
        selfplay_interval=args.selfplay_interval,
        selfplay_eval_games=args.selfplay_eval_games,
        save_every_games=args.save_every,
        expansion=expansion,
    )
    trainer = HierarchicalTrainer(config)
    trainer.train()
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    challenger_snapshot = load_policy_snapshot(args.challenger)
    result: dict[str, Any]

    if args.champion is None:
        result = dict(
            validate_snapshot_vs_starter(
                challenger_snapshot,
                num_games=args.num_games,
                min_score=args.min_score,
                adaptive=not args.no_adaptive,
                stochastic_policy=not args.deterministic,
                worker_epsilon=args.worker_epsilon,
                device=args.device,
            )
        )
    else:
        champion_snapshot = load_policy_snapshot(args.champion)
        result = dict(
            evaluate_challenger(
                challenger_snapshot,
                champion_snapshot,
                num_games=args.num_games,
                adaptive=not args.no_adaptive,
                stochastic_policy=not args.deterministic,
                worker_epsilon=args.worker_epsilon,
                device=args.device,
            )
        )

    print(json.dumps(result, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    summary = inspect_checkpoint(args.path)
    if args.as_json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"File:        {summary['path']}")
        print(f"Type:        {summary['kind']}")
        print(f"Game:        {summary['game']}")
        print(f"Global step: {summary['global_step']}")
        print(f"All finite:  {summary['all_finite']}")
        dims = summary["dimensions"]
        print(
            "Dimensions:  "
            f"planner={dims['planner_state_dim']}, grand={dims['grand_state_dim']}, "
            f"context={dims['context_dim']}, tile={dims['tile_dim']}"
        )
        for name, stats in summary["modules"].items():
            print(
                f"  - {name:14s}: {stats['parameters']:,} params "
                f"({stats['tensors']} tensors, finite={stats['all_finite']})"
            )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    archive_path = export_submission_archive(
        weights_path=args.weights,
        output_archive=args.output,
        adaptive=not args.no_adaptive,
        stochastic_policy=not args.deterministic,
        worker_epsilon=args.worker_epsilon,
    )
    print(f"Exported Kaggle submission archive to {archive_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Main CLI dispatcher."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    if args.command == "train":
        return _cmd_train(args)
    if args.command == "eval":
        return _cmd_eval(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "export":
        return _cmd_export(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


def _forward(subcommand: str, argv: Sequence[str] | None) -> int:
    args = list(sys.argv[1:]) if argv is None else list(argv)
    return main([subcommand, *args])


def train_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dedicated `kaggriculture-train` script entrypoint."""
    return _forward("train", argv)


def eval_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dedicated `kaggriculture-eval` script entrypoint."""
    return _forward("eval", argv)


def inspect_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dedicated `kaggriculture-inspect` script entrypoint."""
    return _forward("inspect", argv)


def export_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dedicated `kaggriculture-export` script entrypoint."""
    return _forward("export", argv)
