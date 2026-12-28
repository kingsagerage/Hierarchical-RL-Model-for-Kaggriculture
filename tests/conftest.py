"""Shared pytest fixtures and synthetic observation/environment helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import pytest
import torch

from kaggriculture_rl.checkpoints import make_policy_snapshot
from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROPS,
    MARKET_I0,
    MARKET_PARAMS,
    REGION_BOUNDS,
    REGIONS,
)
from kaggriculture_rl.models import (
    GrandPlanner,
    ModelDimensions,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
    default_model_dimensions,
)
from kaggriculture_rl.types import PolicySnapshot, TileValue


def make_tiles(unlocked: Sequence[str] = ("NW",)) -> list[list[TileValue]]:
    """Build a 10x10 tile grid where unlocked quadrants are empty (`None`) and others `'LOCKED'`."""
    tiles: list[list[TileValue]] = [
        ["LOCKED" for _ in range(BOARD_SIZE)] for _ in range(BOARD_SIZE)
    ]
    for region in unlocked:
        idx = REGIONS.index(region)
        x0, x1, y0, y1 = REGION_BOUNDS[idx]
        for y in range(y0, y1):
            for x in range(x0, x1):
                tiles[y][x] = None
    return tiles


def make_obs(
    *,
    player: int = 0,
    day: int = 0,
    hour: int = 0,
    money: float = 3000.0,
    opp_money: float = 3000.0,
    farmer: tuple[int, int] = (2, 2),
    hands: Sequence[tuple[int, int]] = (),
    unlocked: Sequence[str] = ("NW",),
    opp_unlocked: Sequence[str] = ("NW",),
    tiles: list[list[TileValue]] | None = None,
    opp_tiles: list[list[TileValue]] | None = None,
    seeds: dict[str, int] | None = None,
    shed: dict[str, int] | None = None,
    inventories: list[dict[str, int]] | None = None,
    prices: dict[str, float] | None = None,
    market_inventory: dict[str, float] | None = None,
    unlocked_shops: Sequence[str] = (),
    hires_today: int | None = None,
) -> dict[str, Any]:
    """Construct a realistic synthetic Kaggriculture observation dictionary."""
    my_farm: dict[str, Any] = {
        "money": float(money),
        "farmer": [farmer[0], farmer[1]],
        "hands": [[hx, hy] for hx, hy in hands],
        "unlocked_quadrants": list(unlocked),
        "tiles": tiles if tiles is not None else make_tiles(unlocked),
    }
    if hires_today is not None:
        my_farm["hires_today"] = hires_today

    opp_farm: dict[str, Any] = {
        "money": float(opp_money),
        "farmer": [2, 2],
        "hands": [],
        "unlocked_quadrants": list(opp_unlocked),
        "tiles": opp_tiles if opp_tiles is not None else make_tiles(opp_unlocked),
    }

    farms = [my_farm, opp_farm] if player == 0 else [opp_farm, my_farm]

    default_prices = {crop: float(MARKET_PARAMS[crop]["base"]) for crop in CROPS}
    if prices:
        default_prices.update(prices)

    default_market_inv = {crop: float(MARKET_I0) for crop in CROPS}
    if market_inventory:
        default_market_inv.update(market_inventory)

    return {
        "player": player,
        "day": day,
        "hour": hour,
        "farms": farms,
        "private": {
            "seeds": dict(seeds) if seeds is not None else {},
            "shed": dict(shed) if shed is not None else {},
            "inventories": (
                list(inventories)
                if inventories is not None
                else [{} for _ in range(1 + len(hands))]
            ),
        },
        "market": {
            "prices": default_prices,
            "inventory": default_market_inv,
        },
        "town": {
            "unlocked_shops": list(unlocked_shops),
        },
    }


@dataclass
class FakeStepState:
    """Minimal stand-in for a `kaggle_environments` step state object."""

    observation: dict[str, Any]
    status: str = "DONE"
    reward: float = 0.0


class FakeTrainerHandle:
    """Minimal stand-in for `env.train([None, opponent])`."""

    def __init__(
        self,
        env: FakeKaggricultureEnv,
        opponent: Any,
        *,
        total_steps: int = 48,
        p0_final_money: float = 3500.0,
        p1_final_money: float = 3000.0,
        p1_status: str = "DONE",
    ) -> None:
        self._env = env
        self._opponent = opponent
        self._total_steps = total_steps
        self._p0_final_money = p0_final_money
        self._p1_final_money = p1_final_money
        self._p1_status = p1_status
        self._step = 0

    def _obs_at(self, step_idx: int, player: int = 0) -> dict[str, Any]:
        day = step_idx // 24
        hour = step_idx % 24
        money0 = 3000.0 + (self._p0_final_money - 3000.0) * (step_idx / max(1, self._total_steps))
        money1 = 3000.0 + (self._p1_final_money - 3000.0) * (step_idx / max(1, self._total_steps))
        return make_obs(
            player=player,
            day=day,
            hour=hour,
            money=money0 if player == 0 else money1,
            opp_money=money1 if player == 0 else money0,
            seeds={"WHEAT": 2},
        )

    def reset(self) -> dict[str, Any]:
        self._step = 0
        obs0 = self._obs_at(0, player=0)
        obs1 = self._obs_at(0, player=1)
        self._env.steps = [[FakeStepState(obs0, "ACTIVE"), FakeStepState(obs1, "ACTIVE")]]
        return obs0

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        del action
        if callable(self._opponent):
            opp_obs = self._obs_at(self._step, player=1)
            self._opponent(opp_obs, None)
        self._step += 1
        done = self._step >= self._total_steps
        obs0 = self._obs_at(self._step, player=0)
        obs1 = self._obs_at(self._step, player=1)
        status0 = "DONE" if done else "ACTIVE"
        status1 = self._p1_status if done else "ACTIVE"
        self._env.steps.append([FakeStepState(obs0, status0), FakeStepState(obs1, status1)])
        return obs0, 0.0, done, {}


class FakeKaggricultureEnv:
    """Lightweight deterministic mock of `kaggle_environments.make('kaggriculture')`."""

    def __init__(
        self,
        *,
        total_steps: int = 48,
        p0_money: float = 3500.0,
        p1_money: float = 3000.0,
        p0_status: str = "DONE",
        p1_status: str = "DONE",
    ) -> None:
        self.total_steps = total_steps
        self.p0_money = p0_money
        self.p1_money = p1_money
        self.p0_status = p0_status
        self.p1_status = p1_status
        self.steps: list[list[FakeStepState]] = []

    def train(self, agents: Sequence[Any]) -> FakeTrainerHandle:
        return FakeTrainerHandle(
            self,
            opponent=agents[1],
            total_steps=self.total_steps,
            p0_final_money=self.p0_money,
            p1_final_money=self.p1_money,
            p1_status=self.p1_status,
        )

    def run(self, agents: Sequence[Any]) -> list[list[FakeStepState]]:
        self.steps = []
        for step_idx in range(self.total_steps):
            day = step_idx // 24
            hour = step_idx % 24
            obs0 = make_obs(
                player=0, day=day, hour=hour, money=self.p0_money, opp_money=self.p1_money
            )
            obs1 = make_obs(
                player=1, day=day, hour=hour, money=self.p1_money, opp_money=self.p0_money
            )
            if callable(agents[0]):
                agents[0](obs0, None)
            if callable(agents[1]):
                agents[1](obs1, None)
            self.steps.append(
                [
                    FakeStepState(obs0, "ACTIVE"),
                    FakeStepState(obs1, "ACTIVE"),
                ]
            )

        final_obs0 = make_obs(
            player=0,
            day=self.total_steps // 24,
            hour=self.total_steps % 24,
            money=self.p0_money,
            opp_money=self.p1_money,
        )
        final_obs1 = make_obs(
            player=1,
            day=self.total_steps // 24,
            hour=self.total_steps % 24,
            money=self.p1_money,
            opp_money=self.p0_money,
        )
        self.steps.append(
            [
                FakeStepState(final_obs0, self.p0_status, self.p0_money),
                FakeStepState(final_obs1, self.p1_status, self.p1_money),
            ]
        )
        return self.steps


def make_env_factory(
    *,
    total_steps: int = 48,
    p0_money: float = 3500.0,
    p1_money: float = 3000.0,
    p0_status: str = "DONE",
    p1_status: str = "DONE",
) -> Callable[[dict[str, Any], bool], FakeKaggricultureEnv]:
    """Return an `env_factory` producing `FakeKaggricultureEnv` instances."""

    def _factory(configuration: dict[str, Any], debug: bool) -> FakeKaggricultureEnv:
        del configuration, debug
        return FakeKaggricultureEnv(
            total_steps=total_steps,
            p0_money=p0_money,
            p1_money=p1_money,
            p0_status=p0_status,
            p1_status=p1_status,
        )

    return _factory


@pytest.fixture
def sample_obs() -> dict[str, Any]:
    return make_obs(seeds={"WHEAT": 3, "CARROT": 1})


@pytest.fixture
def model_dims() -> ModelDimensions:
    return default_model_dimensions()


@pytest.fixture
def cpu_snapshot(model_dims: ModelDimensions) -> PolicySnapshot:
    torch.manual_seed(0)
    spatial = SpatialFarmCNN()
    planners = PlannerExperts(model_dims.planner_state_dim, hidden=model_dims.planner_hidden_dim)
    grand = GrandPlanner(model_dims.grand_state_dim, hidden=model_dims.grand_hidden_dim)
    worker = WorkerTransformer(
        model_dims.tile_dim, model_dims.context_dim, d_model=model_dims.worker_d_model
    )
    return make_policy_snapshot(spatial, planners, grand, worker, game=100, global_step=72_000)
