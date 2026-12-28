"""Observation encoders for spatial CNN, phase planners, grand planner, and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROPS,
    DAYS_PER_GAME,
    MAX_HANDS,
    REGION_BOUNDS,
    REGIONS,
    ROLES,
    SHOPS,
    SPATIAL_CHANNELS,
    TURNS_PER_DAY,
    WORKER_TILE_DIM,
    WORKER_TILE_TYPES,
)
from kaggriculture_rl.economics import crop_value_features
from kaggriculture_rl.geometry import (
    active_worker_count,
    get_worker_pos,
    manhattan,
    nearest_shed_distance,
    one_hot,
)
from kaggriculture_rl.types import FarmState, FloatArray, Observation, TileValue

if TYPE_CHECKING:
    from kaggriculture_rl.planning import FarmPlan


def encode_spatial_board(obs: Observation) -> FloatArray:
    """Encode the current farm into a `[17, 10, 10]` float32 tensor.

    Channels:
        0: empty, 1: locked, 2: weed, 3-7: crop one-hot,
        8: watered_today, 9: harvestable, 10: yield_units / 6,
        11: min(1, age / 20), 12: farmer, 13: hand count,
        14: shed proximity, 15: unlocked, 16: nearest-worker distance / 18.
    """
    player = int(obs["player"])
    farm = obs["farms"][player]
    day = int(obs["day"])

    board = np.zeros((SPATIAL_CHANNELS, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    worker_positions = [get_worker_pos(farm, i) for i in range(active_worker_count(farm))]
    fx, fy = int(farm["farmer"][0]), int(farm["farmer"][1])
    hands = [tuple(hand) for hand in farm.get("hands", [])]

    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            tile = farm["tiles"][y][x]

            if tile is None:
                board[0, y, x] = 1.0
            elif tile == "LOCKED":
                board[1, y, x] = 1.0
            elif isinstance(tile, dict):
                kind = tile.get("kind")
                if kind == "WEED":
                    board[2, y, x] = 1.0
                elif kind == "PLANT":
                    crop = tile.get("crop")
                    if isinstance(crop, str) and crop in CROPS:
                        board[3 + CROPS.index(crop), y, x] = 1.0
                    board[8, y, x] = float(tile.get("watered_today", False))
                    yield_units = float(tile.get("yield_units", 0))
                    board[9, y, x] = float(yield_units > 0)
                    board[10, y, x] = yield_units / 6.0
                    age = day - int(tile.get("planted_day", day))
                    board[11, y, x] = min(1.0, age / 20.0)

            if x == fx and y == fy:
                board[12, y, x] = 1.0

            for hx, hy in hands:
                if x == hx and y == hy:
                    board[13, y, x] += 1.0

            shed_dist = nearest_shed_distance(x, y)
            board[14, y, x] = 1.0 - min(shed_dist, 10) / 10.0
            board[15, y, x] = float(tile != "LOCKED")

            nearest_worker = min(manhattan((x, y), pos) for pos in worker_positions)
            board[16, y, x] = nearest_worker / 18.0

    return board


def board_summary(farm: FarmState) -> FloatArray:
    """Return 10 normalized tile-count summary features for `farm`."""
    empty = 0
    locked = 0
    weeds = 0
    harvestable = 0
    unwatered = 0
    crop_counts: dict[str, int] = {crop: 0 for crop in CROPS}

    for row in farm["tiles"]:
        for tile in row:
            if tile is None:
                empty += 1
                continue
            if tile == "LOCKED":
                locked += 1
                continue
            if not isinstance(tile, dict):
                continue

            kind = tile.get("kind")
            if kind == "WEED":
                weeds += 1
            elif kind == "PLANT":
                crop = tile.get("crop")
                if isinstance(crop, str) and crop in crop_counts:
                    crop_counts[crop] += 1
                if float(tile.get("yield_units", 0)) > 0:
                    harvestable += 1
                if not tile.get("watered_today", False):
                    unwatered += 1

    result = [
        empty / 100.0,
        locked / 100.0,
        weeds / 100.0,
        harvestable / 100.0,
        unwatered / 100.0,
        *(crop_counts[crop] / 100.0 for crop in CROPS),
    ]
    return np.asarray(result, dtype=np.float32)


def encode_planner_state(
    obs: Observation,
    spatial_embedding: FloatArray,
    value_maps: FloatArray,
) -> FloatArray:
    """Encode global farm state, economics, and spatial embedding for `FarmPlanner` (dim 182)."""
    player = int(obs["player"])
    me = obs["farms"][player]
    opp = obs["farms"][1 - player]
    private = obs.get("private", {})
    prices = obs.get("market", {}).get("prices", {})
    unlocked = me.get("unlocked_quadrants", [])
    seeds = private.get("seeds", {})
    shed = private.get("shed", {})

    features: list[float] = [
        float(obs["day"]) / DAYS_PER_GAME,
        float(obs["hour"]) / TURNS_PER_DAY,
        float(me["money"]) / 10000.0,
        float(opp["money"]) / 10000.0,
        len(me.get("hands", [])) / MAX_HANDS,
    ]
    features.extend(float(region in unlocked) for region in REGIONS)
    features.extend(float(seeds.get(crop, 0)) / 20.0 for crop in CROPS)
    features.extend(float(shed.get(crop, 0)) / 100.0 for crop in CROPS)
    features.extend(float(prices.get(crop, 0)) / 300.0 for crop in CROPS)
    features.extend(float(v) for v in board_summary(me))
    features.extend(float(v) for v in board_summary(opp))
    features.extend(float(v) for v in crop_value_features(value_maps))
    features.extend(float(v) for v in spatial_embedding)

    return np.asarray(features, dtype=np.float32)


def encode_grand_state(obs: Observation, value_maps: FloatArray) -> FloatArray:
    """Encode macro game state for `GrandPlanner` (dim 29)."""
    player = int(obs["player"])
    me = obs["farms"][player]
    opp = obs["farms"][1 - player]
    unlocked_shops: list[str] = list(obs.get("town", {}).get("unlocked_shops", []))
    prices = obs.get("market", {}).get("prices", {})

    features: list[float] = [
        float(obs["day"]) / DAYS_PER_GAME,
        len(unlocked_shops) / 8.0,
        float(me["money"]) / 10000.0,
        float(opp["money"]) / 10000.0,
        len(me.get("unlocked_quadrants", [])) / 4.0,
        len(me.get("hands", [])) / MAX_HANDS,
    ]
    features.extend(unlocked_shops.count(shop) / 8.0 for shop in SHOPS)
    features.extend(float(prices.get(crop, 0)) / 300.0 for crop in CROPS)
    features.extend(float(v) for v in crop_value_features(value_maps))

    return np.asarray(features, dtype=np.float32)


def encode_worker_tile(
    tile: TileValue,
    x: int,
    y: int,
    wx: int,
    wy: int,
    tx: int,
    ty: int,
    day: int,
) -> FloatArray:
    """Encode one tile inside a worker's assigned 5x5 region into an 18-dim feature vector."""
    feat = np.zeros(WORKER_TILE_DIM, dtype=np.float32)

    if tile is None:
        feat[WORKER_TILE_TYPES.index("EMPTY")] = 1.0
    elif tile == "LOCKED":
        feat[WORKER_TILE_TYPES.index("LOCKED")] = 1.0
    elif isinstance(tile, dict):
        kind = tile.get("kind")
        if kind == "WEED":
            feat[WORKER_TILE_TYPES.index("WEED")] = 1.0
        elif kind == "PLANT":
            crop = tile.get("crop")
            if isinstance(crop, str) and crop in CROPS:
                feat[WORKER_TILE_TYPES.index(crop)] = 1.0
            feat[-10] = float(tile.get("watered_today", False))
            feat[-9] = float(tile.get("yield_units", 0)) / 6.0
            age = day - int(tile.get("planted_day", day))
            feat[-8] = min(1.0, age / 20.0)
            feat[-7] = float(tile.get("consecutive_unwatered", 0)) / 2.0

    feat[-6:] = [
        x / 9.0,
        y / 9.0,
        (x - wx) / 9.0,
        (y - wy) / 9.0,
        (x - tx) / 9.0,
        (y - ty) / 9.0,
    ]
    return feat


def encode_worker_region(obs: Observation, plan: FarmPlan, worker_idx: int) -> FloatArray:
    """Encode the 25 tiles of `worker_idx`'s assigned quadrant into shape `[25, 18]`."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    wx, wy = get_worker_pos(farm, worker_idx)
    tx = plan.target_x[worker_idx]
    ty = plan.target_y[worker_idx]
    x0, x1, y0, y1 = REGION_BOUNDS[plan.regions[worker_idx]]
    day = int(obs["day"])

    return np.stack(
        [
            encode_worker_tile(farm["tiles"][y][x], x, y, wx, wy, tx, ty, day)
            for y in range(y0, y1)
            for x in range(x0, x1)
        ]
    )


def build_worker_context(
    obs: Observation,
    plan: FarmPlan,
    worker_idx: int,
    planner_hidden: FloatArray,
) -> FloatArray:
    """Build the 289-dim worker context vector combining planner hidden state and local state."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    x, y = get_worker_pos(farm, worker_idx)
    tx = plan.target_x[worker_idx]
    ty = plan.target_y[worker_idx]
    target_value = plan.target_values[worker_idx]

    inventories = obs.get("private", {}).get("inventories", [])
    inventory = inventories[worker_idx] if worker_idx < len(inventories) else {}
    prices = obs.get("market", {}).get("prices", {})

    context: list[float] = [float(v) for v in planner_hidden]
    context.extend(float(v) for v in one_hot(plan.regions[worker_idx], len(REGIONS)))
    context.extend(float(v) for v in one_hot(plan.roles[worker_idx], len(ROLES)))
    context.extend(float(v) for v in one_hot(plan.crops[worker_idx], len(CROPS)))

    context.extend(
        [
            float(obs["day"]) / DAYS_PER_GAME,
            float(obs["hour"]) / TURNS_PER_DAY,
            x / 9.0,
            y / 9.0,
            tx / 9.0,
            ty / 9.0,
            (tx - x) / 9.0,
            (ty - y) / 9.0,
            float(np.tanh(target_value / 500.0)),
        ]
    )
    context.extend(float(inventory.get(crop, 0)) / 20.0 for crop in CROPS)
    context.extend(float(prices.get(crop, 0)) / 300.0 for crop in CROPS)

    return np.asarray(context, dtype=np.float32)


def make_worker_batch(
    obs: Observation,
    plan: FarmPlan,
    hidden_np: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Encode all active workers into batched `(tiles[W, 25, 18], contexts[W, 289])` arrays."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    n_workers = active_worker_count(farm)

    tiles = [encode_worker_region(obs, plan, i) for i in range(n_workers)]
    contexts = [build_worker_context(obs, plan, i, hidden_np) for i in range(n_workers)]
    return (np.stack(tiles), np.stack(contexts))
