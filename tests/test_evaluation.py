"""Unit tests for starter health checks and head-to-head challenger evaluation."""

from __future__ import annotations

from kaggriculture_rl.evaluation import (
    evaluate_challenger,
    is_bad_agent_status,
    validate_snapshot_vs_starter,
)
from kaggriculture_rl.types import PolicySnapshot
from tests.conftest import make_env_factory


def test_is_bad_agent_status() -> None:
    assert is_bad_agent_status("DONE") is False
    assert is_bad_agent_status("ACTIVE") is False
    assert is_bad_agent_status("ERROR") is True
    assert is_bad_agent_status("INVALID") is True
    assert is_bad_agent_status("TIMEOUT") is True


def test_validate_snapshot_vs_starter_healthy_and_error_cases(cpu_snapshot: PolicySnapshot) -> None:
    healthy = validate_snapshot_vs_starter(
        cpu_snapshot,
        num_games=2,
        min_score=100.0,
        device="cpu",
        env_factory=make_env_factory(total_steps=4, p0_money=3200.0, p1_money=3100.0),
    )
    assert healthy["healthy"] is True
    assert healthy["error_matches"] == 0
    assert healthy["mean_score"] == 3150.0

    errored = validate_snapshot_vs_starter(
        cpu_snapshot,
        num_games=2,
        min_score=100.0,
        device="cpu",
        env_factory=make_env_factory(
            total_steps=4, p0_money=3200.0, p1_money=3100.0, p0_status="ERROR"
        ),
    )
    assert errored["healthy"] is False
    assert errored["error_matches"] == 1


def test_evaluate_challenger_alternating_seats(cpu_snapshot: PolicySnapshot) -> None:
    # Seat 0 always ends at $4000, Seat 1 at $3000 -> alternating seats yields 50% win rate
    result = evaluate_challenger(
        cpu_snapshot,
        cpu_snapshot,
        num_games=4,
        device="cpu",
        env_factory=make_env_factory(total_steps=4, p0_money=4000.0, p1_money=3000.0),
    )
    assert result["wins"] == 2
    assert result["ties"] == 0
    assert result["error_matches"] == 0
    assert result["win_rate"] == 0.5
    assert result["mean_margin"] == 0.0
    assert len(result["margins"]) == 4
