"""Heuristic economic valuation, market-price forecasting, and strategic farm value."""

from __future__ import annotations

import math

import numpy as np

from kaggriculture_rl.config import (
    ACTION_OPPORTUNITY_COST,
    BOARD_SIZE,
    CROP_SPECS,
    CROPS,
    DAYS_PER_GAME,
    INVALID_PLANT_VALUE,
    LAND_VALUE,
    MAINTENANCE_TRAVEL_FACTOR,
    MARKET_DEMAND_CONFIDENCE,
    MARKET_I0,
    MARKET_PARAMS,
    SELF_MARKET_IMPACT,
    SHOP_PRODUCTS,
)
from kaggriculture_rl.geometry import (
    active_worker_count,
    get_worker_pos,
    manhattan,
    nearest_shed_distance,
    quadrant_index,
    region_is_unlocked,
)
from kaggriculture_rl.types import FloatArray, Observation


def _market_shape(name: str, x: float, scale: float) -> float:
    """Evaluate a named supply-response curve at non-negative displacement `x`."""
    x = max(0.0, float(x))

    if name == "linear":
        return x
    if name == "sq":
        return x * x
    if name == "sqrt":
        return math.sqrt(x)
    if name == "log":
        return math.log(1.0 + x)
    if name == "log10":
        return math.log10(1.0 + x)
    if name == "hinge":
        if scale <= 0:
            return x
        u = x / scale
        return u + 8.0 * max(0.0, u - 1.0) ** 2
    return x


def estimate_market_price(crop: str, inventory: float) -> float:
    """Estimate market sale price for `crop` at a given aggregate `inventory` level."""
    params = MARKET_PARAMS[crop]
    base = params["base"]
    scale = params["T"]
    inventory = max(0.0, float(inventory))

    if inventory < MARKET_I0:
        distance = MARKET_I0 - inventory
        shape = _market_shape(params["below_func"], distance, scale)
        denominator = _market_shape(params["below_func"], scale, scale)
        amp = params["below_target"] * base / max(denominator, 1e-8)
        price = base + amp * shape
    else:
        distance = inventory - MARKET_I0
        shape = _market_shape(params["above_func"], distance, scale)
        denominator = _market_shape(params["above_func"], scale, scale)
        amp = params["above_target"] * base / max(denominator, 1e-8)
        price = base - amp * shape

    return max(1.0, float(price))


def seed_price(obs: Observation, crop: str) -> float:
    """Return the seed cost for `crop`, preferring `obs['market']['seed_prices']` if present."""
    market_seed_prices = obs.get("market", {}).get("seed_prices", {})
    if crop in market_seed_prices:
        return float(market_seed_prices[crop])
    return float(CROP_SPECS[crop]["seed"])


def expected_market_demand_per_day(obs: Observation, crop: str) -> float:
    """Approximate expected daily town demand for `crop` used in price forecasting."""
    day = int(obs["day"])
    if day < 10:
        center_scale = 1
    elif day < 20:
        center_scale = 2
    else:
        center_scale = 4

    demand = 2.0 * center_scale
    unlocked_shops = obs.get("town", {}).get("unlocked_shops", [])

    for shop in unlocked_shops:
        products = SHOP_PRODUCTS.get(shop, ())
        if crop not in products:
            continue
        multiplier = 2.0 if len(products) == 1 else 1.0
        demand += 6.0 * multiplier

    return demand


def expected_sale_price(
    obs: Observation,
    crop: str,
    days_ahead: int,
    expected_units: float = 1.0,
) -> float:
    """Forecast sale price `days_ahead` days from now by blending model and spot price."""
    market = obs.get("market", {})
    inventory = float(market.get("inventory", {}).get(crop, MARKET_I0))
    current_price = float(market.get("prices", {}).get(crop, MARKET_PARAMS[crop]["base"]))

    demand = (
        expected_market_demand_per_day(obs, crop) * max(0, days_ahead) * MARKET_DEMAND_CONFIDENCE
    )
    own_supply = expected_units * SELF_MARKET_IMPACT
    future_inventory = max(0.0, inventory - demand + own_supply)
    model_price = estimate_market_price(crop, future_inventory)

    return 0.65 * model_price + 0.35 * current_price


def expected_crop_yield(crop: str, available_days: int) -> tuple[float, int]:
    """Return `(expected_units, days_until_final_harvest)` for `crop` over `available_days`."""
    spec = CROP_SPECS[crop]
    days = max(0, int(available_days))
    first = spec["first_yield_day"]

    if days < first:
        return (0.0, first)

    if not spec["ongoing"]:
        harvest_age = min(days, spec["max_yield_day"])
        window_start = (spec["max_yield_day"] + 1) // 2
        bonus_days = max(0, harvest_age - window_start + 1)
        units = min(spec["max_yield"], 1 + bonus_days)
        return (float(units), int(harvest_age))

    interval = max(1, spec["interval"])
    production_events = 1 + (days - first) // interval
    units = min(spec["max_yield"], production_events)
    final_harvest_day = first + (units - 1) * interval
    return (float(units), int(final_harvest_day))


def long_term_plant_value(obs: Observation, crop: str, x: int, y: int) -> float:
    """Estimate net value of planting `crop` at `(x, y)` accounting for seed and labor cost."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    tile = farm["tiles"][y][x]

    if tile is not None:
        return INVALID_PLANT_VALUE

    region_idx = quadrant_index(x, y)
    if not region_is_unlocked(farm, region_idx):
        return INVALID_PLANT_VALUE

    days_remaining = DAYS_PER_GAME - 1 - int(obs["day"])
    expected_units, harvest_days = expected_crop_yield(crop, days_remaining)
    if expected_units <= 0.0:
        return INVALID_PLANT_VALUE

    sale_price = expected_sale_price(obs, crop, harvest_days, expected_units)
    expected_revenue = expected_units * sale_price
    cost_seed = seed_price(obs, crop)

    worker_positions = [get_worker_pos(farm, i) for i in range(active_worker_count(farm))]
    nearest_worker_distance = min(manhattan(pos, (x, y)) for pos in worker_positions)

    watering_actions = harvest_days + 1
    shed_distance = nearest_shed_distance(x, y)
    maintenance_travel_actions = (
        watering_actions * min(shed_distance, 5) * MAINTENANCE_TRAVEL_FACTOR
    )

    total_actions = (
        nearest_worker_distance
        + 1  # plant
        + watering_actions
        + maintenance_travel_actions
        + 1  # harvest
        + shed_distance  # return to shed
        + 1  # place
    )
    labor_cost = ACTION_OPPORTUNITY_COST * total_actions
    return float(expected_revenue - cost_seed - labor_cost)


def build_long_term_value_maps(obs: Observation) -> FloatArray:
    """Compute `[len(CROPS), BOARD_SIZE, BOARD_SIZE]` heuristic planting value maps."""
    values = np.full(
        (len(CROPS), BOARD_SIZE, BOARD_SIZE),
        INVALID_PLANT_VALUE,
        dtype=np.float32,
    )
    for crop_i, crop in enumerate(CROPS):
        for y in range(BOARD_SIZE):
            for x in range(BOARD_SIZE):
                values[crop_i, y, x] = long_term_plant_value(obs, crop, x, y)
    return values


def crop_value_features(value_maps: FloatArray) -> FloatArray:
    """Summarize each crop's value map into `[best_tanh, avg_profitable_tanh]` pairs."""
    features: list[float] = []
    threshold = INVALID_PLANT_VALUE / 2.0

    for crop_i in range(len(CROPS)):
        values = value_maps[crop_i].reshape(-1)
        valid = values[values > threshold]

        if len(valid) == 0:
            best = -500.0
            average = -500.0
        else:
            best = float(valid.max())
            profitable = valid[valid > 0]
            average = float(profitable.mean()) if len(profitable) > 0 else float(valid.mean())

        features.extend([float(np.tanh(best / 500.0)), float(np.tanh(average / 500.0))])

    return np.asarray(features, dtype=np.float32)


def liquid_wealth(obs: Observation) -> float:
    """Estimate liquid wealth: cash, seed inventory, shed goods, carried crops, and land."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    private = obs.get("private", {})
    prices = obs.get("market", {}).get("prices", {})

    value = float(farm["money"])

    seeds = private.get("seeds", {})
    for crop in CROPS:
        value += float(seeds.get(crop, 0)) * seed_price(obs, crop)

    shed = private.get("shed", {})
    for crop in CROPS:
        value += float(shed.get(crop, 0)) * float(prices.get(crop, 0))

    for inv in private.get("inventories", []):
        for crop in CROPS:
            value += float(inv.get(crop, 0)) * float(prices.get(crop, 0))

    for region in farm.get("unlocked_quadrants", []):
        value += float(LAND_VALUE.get(region, 0))

    return float(value)


def existing_plant_value(obs: Observation, tile: dict[str, object], x: int, y: int) -> float:
    """Approximate remaining net economic value of an already-planted tile."""
    crop = tile.get("crop")
    if not isinstance(crop, str) or crop not in CROPS:
        return 0.0

    day = int(obs["day"])
    raw_planted = tile.get("planted_day", day)
    planted_day = int(raw_planted) if isinstance(raw_planted, (int, float)) else day
    age = day - planted_day
    spec = CROP_SPECS[crop]
    days_remaining = DAYS_PER_GAME - 1 - day

    future_units, future_days = expected_crop_yield(
        crop,
        min(days_remaining, max(0, spec["max_yield_day"] + 4 - age)),
    )
    raw_yield = tile.get("yield_units", 0)
    current_yield = float(raw_yield) if isinstance(raw_yield, (int, float)) else 0.0
    units = max(current_yield, future_units)
    price = expected_sale_price(obs, crop, future_days, units)

    shed_distance = nearest_shed_distance(x, y)
    future_action_cost = ACTION_OPPORTUNITY_COST * (max(1, future_days) + shed_distance + 2)
    return max(0.0, float(units * price - future_action_cost))


def strategic_value(obs: Observation) -> float:
    """Compute planner reward metric combining liquid wealth and growing-crop value."""
    value = liquid_wealth(obs)
    player = int(obs["player"])
    farm = obs["farms"][player]

    for y, row in enumerate(farm["tiles"]):
        for x, tile in enumerate(row):
            if isinstance(tile, dict) and tile.get("kind") == "PLANT":
                value += existing_plant_value(obs, tile, x, y)

    return float(value)
