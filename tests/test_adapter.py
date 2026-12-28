"""Unit tests for ArenaAdapter opponent and market momentum adjustments."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.adapter import ArenaAdapter
from kaggriculture_rl.config import CROPS, INVALID_PLANT_VALUE
from kaggriculture_rl.economics import build_long_term_value_maps
from tests.conftest import make_obs, make_tiles


def test_arena_adapter_penalizes_opponent_crowded_crop_and_rewards_rising_price() -> None:
    opp_tiles = make_tiles(("NW",))
    for x in range(5):
        opp_tiles[0][x] = {"kind": "PLANT", "crop": "WHEAT"}

    obs1 = make_obs(opp_tiles=opp_tiles, prices={"WHEAT": 25.0, "CARROT": 35.0})
    obs2 = make_obs(opp_tiles=opp_tiles, prices={"WHEAT": 25.0, "CARROT": 75.0})

    adapter = ArenaAdapter(alpha=0.5)
    adapter.update(obs1)
    assert adapter.initialized is True
    assert np.isclose(adapter.opponent_crop_ema[CROPS.index("WHEAT")], 5.0 / 25.0)

    adapter.update(obs2)
    assert adapter.price_trend[CROPS.index("CARROT")] > 0.0

    base_maps = build_long_term_value_maps(obs2)
    adjusted = adapter.adjust_value_maps(base_maps)

    wheat_i = CROPS.index("WHEAT")
    carrot_i = CROPS.index("CARROT")

    # Empty NW tile adjusted downward for opponent's WHEAT, upward for rising CARROT.
    assert adjusted[wheat_i, 4, 4] < base_maps[wheat_i, 4, 4]
    assert adjusted[carrot_i, 4, 4] > base_maps[carrot_i, 4, 4]
    # Locked SE tile stays untouched.
    assert adjusted[wheat_i, 9, 9] == INVALID_PLANT_VALUE
