"""Unit tests for FrozenHierarchyAgent inference, freezing, and episode reset."""

from __future__ import annotations

from pathlib import Path

from kaggriculture_rl.agent import FrozenHierarchyAgent, make_submission_agent
from kaggriculture_rl.checkpoints import save_policy_snapshot
from kaggriculture_rl.types import PolicySnapshot
from tests.conftest import make_obs


def test_frozen_agent_is_eval_and_no_grad(cpu_snapshot: PolicySnapshot) -> None:
    agent = FrozenHierarchyAgent(cpu_snapshot, device="cpu")
    for module in (agent.spatial_net, agent.planners, agent.grand_planner, agent.worker):
        assert module.training is False
        assert all(not p.requires_grad for p in module.parameters())


def test_frozen_agent_stochastic_deterministic_and_clock_reset(
    cpu_snapshot: PolicySnapshot,
) -> None:
    for stochastic in (True, False):
        agent = FrozenHierarchyAgent(
            cpu_snapshot,
            adaptive=True,
            stochastic_policy=stochastic,
            worker_epsilon=0.0,
            device="cpu",
        )
        obs_d0 = make_obs(day=0, hour=0, hands=[(4, 4)])
        action = agent(obs_d0)
        assert set(action.keys()) == {"farmer", "hands", "market"}
        assert isinstance(action["farmer"], list)
        assert len(action["hands"]) == 1
        assert agent.previous_day == 0

        # Advance to day 1, hour 3
        obs_d1 = make_obs(day=1, hour=3)
        agent(obs_d1)
        assert agent.previous_day == 1
        assert agent.last_clock == 27

        # Clock goes backward -> automatic episode reset
        obs_new_game = make_obs(day=0, hour=0)
        agent(obs_new_game)
        assert agent.previous_day == 0
        assert agent.last_clock == 0


def test_make_submission_agent_loads_from_disk(
    tmp_path: Path,
    cpu_snapshot: PolicySnapshot,
) -> None:
    weights = save_policy_snapshot(tmp_path / "champion_latest.pt", cpu_snapshot)
    agent = make_submission_agent(weights, device="cpu")
    action = agent(make_obs(day=0, hour=0))
    assert "farmer" in action and "market" in action
