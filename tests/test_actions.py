"""Unit tests for worker masks, action translation, expansion floor, and market orders."""

from __future__ import annotations

from kaggriculture_rl.actions import (
    apply_expansion_floor,
    carried_item_for_worker,
    estimated_hire_batch_cost,
    fib_hire_cost,
    make_kaggle_action,
    next_land_purchase_cost,
    planner_market_actions,
    worker_action_to_kaggle,
    worker_mask,
)
from kaggriculture_rl.config import WORKER_ACTIONS
from kaggriculture_rl.planning import FarmPlan
from tests.conftest import make_obs, make_tiles


def test_worker_mask_bounds_locked_weed_plant_and_shed() -> None:
    tiles = make_tiles(("NW",))
    tiles[0][0] = {"kind": "WEED"}
    tiles[4][4] = {
        "kind": "PLANT",
        "crop": "WHEAT",
        "planted_day": 0,
        "watered_today": False,
        "yield_units": 3,
    }
    obs = make_obs(
        day=3,
        farmer=(0, 0),
        hands=[(4, 4), (2, 2)],
        tiles=tiles,
        seeds={"WHEAT": 1, "MELON": 0},
        inventories=[{}, {"WHEAT": 2}, {}],
    )

    # Farmer at (0, 0) on WEED: PASS, SOUTH, EAST, DIG legal; NORTH/WEST out-of-bounds
    m0 = worker_mask(obs, 0)
    assert m0[0] and m0[2] and m0[3] and m0[7]
    assert not m0[1] and not m0[4] and not m0[5] and not m0[6] and not m0[13]

    # Hand 1 at (4, 4) on mature unwatered WHEAT with inventory:
    # PASS, NORTH, WEST legal; EAST/SOUTH locked; WATER, HARVEST, PLACE legal
    m1 = worker_mask(obs, 1)
    assert m1[0] and m1[1] and m1[4] and m1[5] and m1[6] and m1[13]
    assert not m1[2] and not m1[3]

    # Hand 2 at (2, 2) on empty tile with WHEAT seed only
    m2 = worker_mask(obs, 2)
    assert m2[8]  # PLANT WHEAT
    assert not m2[12]  # PLANT MELON


def test_carried_item_and_action_conversion() -> None:
    obs = make_obs(
        inventories=[{"WHEAT": 1, "MELON": 2}],
        prices={"WHEAT": 25.0, "MELON": 250.0},
    )
    assert carried_item_for_worker(obs, 0) == ("MELON", 2)
    assert carried_item_for_worker(obs, 1) is None

    assert worker_action_to_kaggle(8, obs, 0) == ["PLANT", "WHEAT"]
    assert worker_action_to_kaggle(13, obs, 0) == ["PLACE", "MELON", 2]
    # PLACE without carried inventory gracefully degrades to PASS
    assert worker_action_to_kaggle(13, obs, 1) == ["PASS"]
    assert worker_action_to_kaggle(0, obs, 0) == ["PASS"]
    assert len(WORKER_ACTIONS) == 14


def test_hire_and_land_cost_helpers() -> None:
    assert [fib_hire_cost(i) for i in range(6)] == [1.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    assert estimated_hire_batch_cost(0, 4) == 7.0
    assert estimated_hire_batch_cost(2, 2) == 5.0

    assert next_land_purchase_cost({"unlocked_quadrants": ["NW"]}) == 1000.0
    assert next_land_purchase_cost({"unlocked_quadrants": ["NW", "NE"]}) == 2000.0
    assert next_land_purchase_cost({"unlocked_quadrants": ["NW", "NE", "SW"]}) == 4000.0
    assert next_land_purchase_cost({"unlocked_quadrants": ["NW", "NE", "SW", "SE"]}) is None


def test_apply_expansion_floor_rules() -> None:
    # Day 0, $2000 (>= 1000 + 750 reserve), 1 region -> force 2 hands and buy_land=1
    obs = make_obs(day=0, money=2000.0, unlocked=("NW",))
    assert apply_expansion_floor(obs, hire_count=0, buy_land=0) == (2, 1)
    # Planner can still request > 2 hands
    assert apply_expansion_floor(obs, hire_count=4, buy_land=0) == (4, 1)

    # Insufficient cash reserve -> do not force land
    poor = make_obs(day=0, money=1500.0, unlocked=("NW",))
    assert apply_expansion_floor(poor, hire_count=0, buy_land=0) == (2, 0)

    # Day 18 is inclusive; day 19 stops forcing land
    day18 = make_obs(day=18, money=3000.0, unlocked=("NW",))
    day19 = make_obs(day=19, money=3000.0, unlocked=("NW",))
    assert apply_expansion_floor(day18, hire_count=1, buy_land=0) == (2, 1)
    assert apply_expansion_floor(day19, hire_count=1, buy_land=0) == (2, 0)
    # Learned land purchase still allowed after day 18
    assert apply_expansion_floor(day19, hire_count=2, buy_land=1) == (2, 1)

    # All 4 regions unlocked -> buy_land always cleared to 0
    full = make_obs(day=5, money=9000.0, unlocked=("NW", "NE", "SW", "SE"))
    assert apply_expansion_floor(full, hire_count=2, buy_land=1) == (2, 0)


def test_planner_market_actions_and_make_kaggle_action() -> None:
    plan = FarmPlan(
        hire_count=2,
        buy_land=1,
        regions=[0] * 5,
        roles=[0] * 5,
        crops=[0] * 5,
        target_x=[2] * 5,
        target_y=[2] * 5,
        target_values=[100.0] * 5,
    )

    # Non-zero hour sells shed crops only
    obs_midday = make_obs(day=2, hour=5, money=3000.0, shed={"WHEAT": 4})
    assert planner_market_actions(obs_midday, plan) == [["SELL", "WHEAT", 4]]

    # Hour 0 sells, buys land, hires 2 hands, and buys seeds within budget and 10-order cap
    obs_morning = make_obs(day=2, hour=0, money=3000.0, shed={"WHEAT": 4}, unlocked=("NW",))
    orders = planner_market_actions(obs_morning, plan)
    assert orders[0] == ["SELL", "WHEAT", 4]
    assert ["BUY_LAND"] in orders
    assert orders.count(["HIRE"]) == 2
    assert any(o[0] == "BUY_SEED" and o[1] == "WHEAT" for o in orders)
    assert len(orders) <= 10

    kaggle_act = make_kaggle_action(obs_morning, plan, [0])
    assert kaggle_act["farmer"] == ["PASS"]
    assert kaggle_act["hands"] == []
    assert kaggle_act["market"] == orders
