"""Unit tests for worker shaped rewards and terminal game reward."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.planning import FarmPlan
from kaggriculture_rl.rewards import terminal_game_reward, worker_reward
from tests.conftest import make_obs, make_tiles


def _plan(tx: int = 2, ty: int = 2, crop_idx: int = 0) -> FarmPlan:
    return FarmPlan(
        hire_count=0,
        buy_land=0,
        regions=[0] * 5,
        roles=[0] * 5,
        crops=[crop_idx] * 5,
        target_x=[tx] * 5,
        target_y=[ty] * 5,
        target_values=[100.0] * 5,
    )


def test_terminal_game_reward_bounds_and_symmetry() -> None:
    assert terminal_game_reward(3000.0, 3000.0) == 0.0
    pos = terminal_game_reward(8000.0, 3000.0)
    neg = terminal_game_reward(3000.0, 8000.0)
    assert np.isclose(pos, -neg)
    assert 0.0 < pos < 10.0


def test_worker_reward_movement_and_pass() -> None:
    plan = _plan(tx=4, ty=2)
    before = make_obs(farmer=(2, 2))
    closer = make_obs(farmer=(3, 2))
    farther = make_obs(farmer=(1, 2))

    # EAST moves closer (+0.05 - 0.005 = +0.045)
    assert np.isclose(worker_reward(before, closer, plan, 0, 3), 0.045)
    # WEST moves farther (-0.05 - 0.005 = -0.055)
    assert np.isclose(worker_reward(before, farther, plan, 0, 4), -0.055)
    # PASS incurs base -0.005 and extra -0.01
    assert np.isclose(worker_reward(before, before, plan, 0, 0), -0.015)


def test_worker_reward_plant_water_harvest_dig_and_place() -> None:
    plan = _plan(tx=2, ty=2, crop_idx=0)  # WHEAT at (2, 2)

    # PLANT goal crop at target tile -> +0.30 + 0.50 + 1.00 - 0.005 = +1.795
    obs_empty = make_obs(farmer=(2, 2))
    planted_tiles = make_tiles(("NW",))
    planted_tiles[2][2] = {
        "kind": "PLANT",
        "crop": "WHEAT",
        "watered_today": False,
        "yield_units": 0,
    }
    obs_planted = make_obs(farmer=(2, 2), tiles=planted_tiles)
    assert np.isclose(worker_reward(obs_empty, obs_planted, plan, 0, 8), 1.795)

    # WATER unwatered plant -> +0.50 - 0.005 = +0.495
    watered_tiles = make_tiles(("NW",))
    watered_tiles[2][2] = {
        "kind": "PLANT",
        "crop": "WHEAT",
        "watered_today": True,
        "yield_units": 4,
    }
    obs_watered = make_obs(farmer=(2, 2), tiles=watered_tiles)
    assert np.isclose(worker_reward(obs_planted, obs_watered, plan, 0, 5), 0.495)

    # HARVEST mature plant (yield 4 -> cleared) -> +1.00 + 0.002 * 4 * 25 - 0.005 = +1.195
    assert np.isclose(worker_reward(obs_watered, obs_empty, plan, 0, 6), 1.195)

    # DIG weed -> +0.30 - 0.005 = +0.295
    weed_tiles = make_tiles(("NW",))
    weed_tiles[2][2] = {"kind": "WEED"}
    obs_weed = make_obs(farmer=(2, 2), tiles=weed_tiles)
    assert np.isclose(worker_reward(obs_weed, obs_empty, plan, 0, 7), 0.295)

    # PLACE into shed -> +0.80 - 0.005 = +0.795
    obs_carry = make_obs(farmer=(4, 4), inventories=[{"WHEAT": 4}], shed={})
    obs_placed = make_obs(farmer=(4, 4), inventories=[{}], shed={"WHEAT": 4})
    assert np.isclose(worker_reward(obs_carry, obs_placed, plan, 0, 13), 0.795)
