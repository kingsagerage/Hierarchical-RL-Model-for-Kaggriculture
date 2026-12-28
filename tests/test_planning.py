"""Unit tests for spatial targeting, warmup planning, and PPO/deterministic plan builders."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kaggriculture_rl.config import BOARD_SIZE, CROPS, MAX_WORKERS, ROLES
from kaggriculture_rl.economics import build_long_term_value_maps
from kaggriculture_rl.encoding import encode_planner_state
from kaggriculture_rl.models import FarmPlanner, GrandPlanner, default_model_dimensions
from kaggriculture_rl.planning import (
    best_plant_target,
    choose_phase,
    deterministic_plan,
    heuristic_warmup_plan,
    role_target,
    sample_plan_train,
)
from tests.conftest import make_obs, make_tiles


def test_role_target_prioritizes_carrying_harvest_water_weed_then_plant() -> None:
    tiles = make_tiles(("NW",))
    tiles[1][1] = {
        "kind": "PLANT",
        "crop": "WHEAT",
        "planted_day": 0,
        "watered_today": False,
        "yield_units": 4,
    }
    tiles[2][2] = {"kind": "WEED"}
    obs = make_obs(day=3, farmer=(0, 0), tiles=tiles)
    value_maps = build_long_term_value_maps(obs)
    logits = np.zeros((len(CROPS), BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # Carrying overrides to nearest shed access
    obs_carry = make_obs(day=3, farmer=(0, 0), tiles=tiles, inventories=[{"WHEAT": 1}])
    tx, ty, _ = role_target(obs_carry, 0, 0, ROLES.index("PLANT"), 0, logits, value_maps, 0.0)
    assert (tx, ty) == (4, 4)

    # HARVEST picks mature tile (1, 1)
    tx, ty, _ = role_target(obs, 0, 0, ROLES.index("HARVEST"), 0, logits, value_maps, 0.0)
    assert (tx, ty) == (1, 1)

    # CLEAR picks weed at (2, 2)
    tx, ty, _ = role_target(obs, 0, 0, ROLES.index("CLEAR"), 0, logits, value_maps, 0.0)
    assert (tx, ty) == (2, 2)

    # PLANT picks an empty tile in NW
    plant_res = best_plant_target(obs, 0, 0, logits, value_maps, cnn_weight=0.5)
    assert plant_res is not None
    px, py, _ = plant_res
    assert tiles[py][px] is None


def test_heuristic_warmup_plan_and_choose_phase() -> None:
    dims = default_model_dimensions()
    obs = make_obs(day=0, money=3000.0)
    value_maps = build_long_term_value_maps(obs)
    logits = np.zeros((len(CROPS), BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    plan = heuristic_warmup_plan(obs, logits, value_maps)
    assert plan.hire_count == 2
    assert plan.buy_land == 1
    assert len(plan.regions) == MAX_WORKERS
    assert len(plan.target_x) == MAX_WORKERS

    grand = GrandPlanner(dims.grand_state_dim)
    phase, logp, val = choose_phase(grand, obs, value_maps, deterministic=True)
    assert 0 <= phase < 4
    assert torch.isfinite(logp).all()
    assert torch.isfinite(val).all()


def test_sample_plan_train_records_forced_ppo_masks_and_guards_nan() -> None:
    dims = default_model_dimensions()
    obs = make_obs(day=0, money=3000.0, unlocked=("NW",))
    value_maps = build_long_term_value_maps(obs)
    logits = np.zeros((len(CROPS), BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    planner = FarmPlanner(dims.planner_state_dim, hidden_dim=dims.planner_hidden_dim)
    state = torch.tensor(
        encode_planner_state(obs, np.zeros(128, dtype=np.float32), value_maps),
        dtype=torch.float32,
    )[None]
    out = planner(state, planner.initial_hidden())

    # Force raw logits strongly toward hire=0 and land=0 so expansion floor overrides both.
    out["hire"] = torch.tensor([[50.0, -50.0, -50.0, -50.0, -50.0]])
    out["land"] = torch.tensor([[50.0, -50.0]])

    plan, actions, logp, val = sample_plan_train(out, obs, logits, value_maps, cnn_weight=0.5)
    assert plan.hire_count == 2
    assert plan.buy_land == 1
    assert actions["ppo_hire_active"] is False
    assert actions["ppo_land_active"] is False
    assert all(r == 0 for r in plan.regions)  # only NW unlocked
    assert np.isfinite(logp) and np.isfinite(val)

    det_plan = deterministic_plan(out, obs, logits, value_maps, cnn_weight=0.85)
    assert det_plan.hire_count == 2
    assert det_plan.buy_land == 1
    assert all(r == 0 for r in det_plan.regions)

    # Non-finite logits must raise FloatingPointError
    bad_out = dict(out)
    bad_out["hire"] = torch.tensor([[float("nan"), 0.0, 0.0, 0.0, 0.0]])
    with pytest.raises(FloatingPointError):
        sample_plan_train(bad_out, obs, logits, value_maps, cnn_weight=0.5)
