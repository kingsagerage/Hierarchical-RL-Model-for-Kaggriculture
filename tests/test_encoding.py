"""Unit tests for spatial, planner, grand-planner, and worker encoders."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROPS,
    SPATIAL_CHANNELS,
    SPATIAL_EMBED_DIM,
    WORKER_TILE_DIM,
)
from kaggriculture_rl.economics import build_long_term_value_maps
from kaggriculture_rl.encoding import (
    board_summary,
    build_worker_context,
    encode_grand_state,
    encode_planner_state,
    encode_spatial_board,
    encode_worker_region,
    encode_worker_tile,
    make_worker_batch,
)
from kaggriculture_rl.models import default_model_dimensions
from kaggriculture_rl.planning import FarmPlan
from tests.conftest import make_obs, make_tiles


def test_encode_spatial_board_shapes_and_channels() -> None:
    tiles = make_tiles(("NW",))
    tiles[1][1] = {"kind": "WEED"}
    tiles[2][3] = {
        "kind": "PLANT",
        "crop": "TOMATO",
        "planted_day": 1,
        "watered_today": True,
        "yield_units": 3,
    }
    obs = make_obs(day=5, farmer=(0, 0), hands=[(4, 4)], tiles=tiles)

    board = encode_spatial_board(obs)
    assert board.shape == (SPATIAL_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    assert board.dtype == np.float32
    assert board[0, 0, 0] == 1.0  # empty
    assert board[1, 9, 9] == 1.0  # locked
    assert board[2, 1, 1] == 1.0  # weed
    assert board[3 + CROPS.index("TOMATO"), 2, 3] == 1.0
    assert board[8, 2, 3] == 1.0  # watered
    assert board[9, 2, 3] == 1.0  # harvestable
    assert np.isclose(board[10, 2, 3], 0.5)
    assert board[12, 0, 0] == 1.0  # farmer
    assert board[13, 4, 4] == 1.0  # hand
    assert board[14, 4, 4] == 1.0  # shed proximity == 1 at shed
    assert board[15, 0, 0] == 1.0  # unlocked
    assert board[15, 9, 9] == 0.0  # locked


def test_planner_and_grand_state_dimensions_match_architecture() -> None:
    dims = default_model_dimensions()
    obs = make_obs(unlocked_shops=["BAKERY", "PIZZA_SHOP"])
    value_maps = build_long_term_value_maps(obs)
    embedding = np.zeros(SPATIAL_EMBED_DIM, dtype=np.float32)

    summary = board_summary(obs["farms"][0])
    assert summary.shape == (10,)
    assert np.isclose(summary[0], 0.25)  # 25 empty NW tiles
    assert np.isclose(summary[1], 0.75)  # 75 locked tiles

    planner_state = encode_planner_state(obs, embedding, value_maps)
    grand_state = encode_grand_state(obs, value_maps)
    assert planner_state.shape == (dims.planner_state_dim,)
    assert planner_state.shape == (182,)
    assert grand_state.shape == (dims.grand_state_dim,)
    assert grand_state.shape == (29,)


def test_worker_encoders_and_batch_shapes() -> None:
    dims = default_model_dimensions()
    obs = make_obs(farmer=(1, 1), hands=[(2, 2), (3, 3)])
    plan = FarmPlan(
        hire_count=2,
        buy_land=0,
        regions=[0, 0, 0, 0, 0],
        roles=[0, 1, 2, 3, 4],
        crops=[0, 1, 2, 3, 4],
        target_x=[4, 4, 4, 4, 4],
        target_y=[4, 4, 4, 4, 4],
        target_values=[100.0] * 5,
    )
    hidden = np.zeros(dims.planner_hidden_dim, dtype=np.float32)

    tile_vec = encode_worker_tile(None, 1, 1, 1, 1, 4, 4, 0)
    assert tile_vec.shape == (WORKER_TILE_DIM,)
    assert tile_vec.shape == (18,)

    region = encode_worker_region(obs, plan, 0)
    assert region.shape == (25, 18)

    context = build_worker_context(obs, plan, 0, hidden)
    assert context.shape == (dims.context_dim,)
    assert context.shape == (289,)

    tiles_batch, contexts_batch = make_worker_batch(obs, plan, hidden)
    assert tiles_batch.shape == (3, 25, 18)
    assert contexts_batch.shape == (3, 289)
