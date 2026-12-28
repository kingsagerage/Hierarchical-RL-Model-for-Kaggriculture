"""Unit tests for economic heuristics, market pricing, and strategic valuation."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import BOARD_SIZE, CROPS, INVALID_PLANT_VALUE, MARKET_I0, MARKET_PARAMS
from kaggriculture_rl.economics import (
    build_long_term_value_maps,
    crop_value_features,
    estimate_market_price,
    existing_plant_value,
    expected_crop_yield,
    expected_market_demand_per_day,
    expected_sale_price,
    liquid_wealth,
    long_term_plant_value,
    seed_price,
    strategic_value,
)
from tests.conftest import make_obs, make_tiles


def test_estimate_market_price_monotonic_around_equilibrium() -> None:
    for crop in CROPS:
        base = MARKET_PARAMS[crop]["base"]
        at_eq = estimate_market_price(crop, MARKET_I0)
        scarcity = estimate_market_price(crop, MARKET_I0 - 200)
        oversupply = estimate_market_price(crop, MARKET_I0 + 200)
        extreme_oversupply = estimate_market_price(crop, MARKET_I0 + 50_000)

        assert np.isclose(at_eq, base)
        assert scarcity > at_eq
        assert oversupply < at_eq
        assert extreme_oversupply >= 1.0


def test_seed_price_prefers_live_market_override() -> None:
    obs = make_obs()
    assert seed_price(obs, "WHEAT") == 10.0

    obs["market"]["seed_prices"] = {"WHEAT": 17.5}
    assert seed_price(obs, "WHEAT") == 17.5


def test_expected_market_demand_scales_with_day_and_shops() -> None:
    early = make_obs(day=2, unlocked_shops=[])
    mid = make_obs(day=15, unlocked_shops=[])
    late = make_obs(day=25, unlocked_shops=["PET_CAFE", "FARMERS_MARKET"])

    assert expected_market_demand_per_day(early, "CARROT") == 2.0
    assert expected_market_demand_per_day(mid, "CARROT") == 4.0
    # Late center (8) + PET_CAFE single-product (12) + FARMERS_MARKET multi-product (6) = 26
    assert expected_market_demand_per_day(late, "CARROT") == 26.0


def test_expected_crop_yield_onetime_and_ongoing() -> None:
    assert expected_crop_yield("WHEAT", 1) == (0.0, 2)
    assert expected_crop_yield("WHEAT", 10) == (4.0, 4)

    assert expected_crop_yield("TOMATO", 7) == (0.0, 8)
    assert expected_crop_yield("TOMATO", 20) == (4.0, 11)

    assert expected_crop_yield("STRAWBERRY", 12) == (2.0, 12)


def test_long_term_value_maps_and_features() -> None:
    obs = make_obs(day=0, unlocked=("NW",))
    maps = build_long_term_value_maps(obs)
    assert maps.shape == (len(CROPS), BOARD_SIZE, BOARD_SIZE)
    assert maps.dtype == np.float32

    # Locked NE quadrant tiles must be invalid.
    assert maps[0, 0, 7] == INVALID_PLANT_VALUE
    # Empty NW tile on day 0 has finite value.
    assert long_term_plant_value(obs, "WHEAT", 4, 4) > INVALID_PLANT_VALUE / 2

    # On final day (day=29), 0 days remain so no crop can mature.
    last_day = make_obs(day=29, unlocked=("NW",))
    assert long_term_plant_value(last_day, "WHEAT", 4, 4) == INVALID_PLANT_VALUE

    feats = crop_value_features(maps)
    assert feats.shape == (2 * len(CROPS),)
    assert np.all(np.abs(feats) <= 1.0)


def test_expected_sale_price_and_wealth_metrics() -> None:
    tiles = make_tiles(("NW",))
    tiles[4][4] = {
        "kind": "PLANT",
        "crop": "WHEAT",
        "planted_day": 0,
        "watered_today": True,
        "yield_units": 4,
    }
    obs = make_obs(
        day=3,
        money=1000.0,
        unlocked=("NW", "NE"),
        tiles=tiles,
        seeds={"WHEAT": 2},
        shed={"WHEAT": 5},
        inventories=[{"CARROT": 3}],
    )

    assert expected_sale_price(obs, "WHEAT", 4, 4.0) > 0.0
    # 1000 cash + 2*10 seeds + 5*25 shed + 3*35 inv + 1000 NE land = 2250
    assert np.isclose(liquid_wealth(obs), 2250.0)
    plant_val = existing_plant_value(obs, tiles[4][4], 4, 4)  # type: ignore[arg-type]
    assert plant_val > 0.0
    assert np.isclose(strategic_value(obs), liquid_wealth(obs) + plant_val)
