"""Unit tests for CLI commands and Kaggle submission export archive."""

from __future__ import annotations

import importlib.util
import json
import tarfile
from pathlib import Path

import pytest

from kaggriculture_rl.checkpoints import save_policy_snapshot
from kaggriculture_rl.cli import build_parser, main
from kaggriculture_rl.types import PolicySnapshot
from tests.conftest import make_obs


def test_cli_inspect_snapshot_text_and_json(
    tmp_path: Path,
    cpu_snapshot: PolicySnapshot,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap_path = save_policy_snapshot(tmp_path / "champion_latest.pt", cpu_snapshot)

    assert main(["inspect", str(snap_path)]) == 0
    text_out = capsys.readouterr().out
    assert "policy_snapshot" in text_out
    assert "All finite:  True" in text_out

    assert main(["inspect", str(snap_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["kind"] == "policy_snapshot"
    assert payload["game"] == 100
    assert payload["all_finite"] is True
    assert payload["dimensions"]["planner_state_dim"] == 182
    assert payload["dimensions"]["grand_state_dim"] == 29
    assert payload["dimensions"]["context_dim"] == 289


def test_cli_export_builds_runnable_submission_archive(
    tmp_path: Path,
    cpu_snapshot: PolicySnapshot,
    capsys: pytest.CaptureFixture[str],
) -> None:
    snap_path = save_policy_snapshot(tmp_path / "champion_latest.pt", cpu_snapshot)
    archive_path = tmp_path / "submission.tar.gz"

    assert main(["export", "--weights", str(snap_path), "--output", str(archive_path)]) == 0
    assert "Exported Kaggle submission archive" in capsys.readouterr().out
    assert archive_path.is_file()

    extract_dir = tmp_path / "extracted"
    extract_dir.mkdir()
    with tarfile.open(archive_path, "r:gz") as tar:
        names = set(tar.getnames())
        assert "main.py" in names
        assert "champion_latest.pt" in names
        assert "kaggriculture_rl/agent.py" in names
        tar.extractall(extract_dir, filter="data")

    # Dynamically import and invoke the extracted submission main.py::agent
    spec = importlib.util.spec_from_file_location("submission_main", extract_dir / "main.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    action = module.agent(make_obs(day=0, hour=0))
    assert set(action.keys()) == {"farmer", "hands", "market"}


def test_cli_parser_accepts_train_and_eval_flags(tmp_path: Path) -> None:
    parser = build_parser()
    train_args = parser.parse_args(
        [
            "train",
            "--output-dir",
            str(tmp_path),
            "--num-games",
            "5",
            "--no-resume",
            "--device",
            "cpu",
            "--seed",
            "7",
        ]
    )
    assert train_args.command == "train"
    assert train_args.num_games == 5
    assert train_args.no_resume is True

    eval_args = parser.parse_args(
        [
            "eval",
            "--challenger",
            str(tmp_path / "c.pt"),
            "--champion",
            str(tmp_path / "b.pt"),
            "--num-games",
            "4",
            "--deterministic",
        ]
    )
    assert eval_args.command == "eval"
    assert eval_args.deterministic is True
