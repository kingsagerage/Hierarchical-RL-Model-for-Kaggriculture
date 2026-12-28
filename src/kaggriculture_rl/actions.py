"""Legal worker action masks, action translation, expansion floor, and market execution."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROP_SPECS,
    CROPS,
    DEFAULT_EXPANSION_CONFIG,
    FARM_HAND_COST_MULT,
    MAX_HANDS,
    MAX_WORKERS,
    REGIONS,
    ROLES,
    WORKER_ACTIONS,
    ExpansionConfig,
)
from kaggriculture_rl.economics import seed_price
from kaggriculture_rl.geometry import get_worker_pos, is_shed_access
from kaggriculture_rl.types import BoolArray, FarmState, KaggleAction, Observation

if TYPE_CHECKING:
    from kaggriculture_rl.planning import FarmPlan


def worker_mask(obs: Observation, worker_idx: int) -> BoolArray:
    """Return a boolean legal-action mask of shape `[len(WORKER_ACTIONS)]` for `worker_idx`."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    x, y = get_worker_pos(farm, worker_idx)
    tile = farm["tiles"][y][x]

    mask: BoolArray = np.zeros(len(WORKER_ACTIONS), dtype=bool)
    mask[0] = True  # PASS

    moves = (
        (1, 0, -1),  # NORTH
        (2, 0, 1),  # SOUTH
        (3, 1, 0),  # EAST
        (4, -1, 0),  # WEST
    )
    for action_i, dx, dy in moves:
        nx, ny = x + dx, y + dy
        if 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE and farm["tiles"][ny][nx] != "LOCKED":
            mask[action_i] = True

    if isinstance(tile, dict):
        kind = tile.get("kind")
        if kind == "WEED":
            mask[7] = True  # DIG
        elif kind == "PLANT":
            if not tile.get("watered_today", False):
                mask[5] = True  # WATER

            crop = tile.get("crop")
            day = int(obs["day"])
            raw_planted = tile.get("planted_day")
            planted_day = int(raw_planted) if raw_planted is not None else day
            age = day - planted_day
            if (
                isinstance(crop, str)
                and crop in CROP_SPECS
                and age >= CROP_SPECS[crop]["first_yield_day"]
                and float(tile.get("yield_units", 0)) > 0
            ):
                mask[6] = True  # HARVEST

    if tile is None:
        seeds = obs.get("private", {}).get("seeds", {})
        for crop_i, crop in enumerate(CROPS):
            mask[8 + crop_i] = float(seeds.get(crop, 0)) > 0

    inventories = obs.get("private", {}).get("inventories", [])
    if worker_idx < len(inventories) and is_shed_access(x, y):
        carrying = sum(inventories[worker_idx].values()) > 0
        if carrying:
            mask[13] = True  # PLACE

    return mask


def carried_item_for_worker(obs: Observation, worker_idx: int) -> tuple[str, int] | None:
    """Return `(item, amount)` for the highest-value item carried by `worker_idx`, if any."""
    inventories = obs.get("private", {}).get("inventories", [])
    if worker_idx >= len(inventories):
        return None

    inventory = inventories[worker_idx]
    if not inventory:
        return None

    prices = obs.get("market", {}).get("prices", {})
    available = [(item, amount) for item, amount in inventory.items() if amount > 0]
    if not available:
        return None

    item, amount = max(available, key=lambda pair: float(prices.get(pair[0], 0)) * pair[1])
    return (str(item), int(amount))


def worker_action_to_kaggle(
    action_idx: int,
    obs: Observation,
    worker_idx: int,
) -> list[str | int]:
    """Convert an internal worker action index into a Kaggriculture action command list."""
    op, arg = WORKER_ACTIONS[action_idx]

    if op == "PLANT" and arg is not None:
        return ["PLANT", arg]

    if op == "PLACE":
        carried = carried_item_for_worker(obs, worker_idx)
        if carried is None:
            return ["PASS"]
        item, amount = carried
        return ["PLACE", item, amount]

    return [op]


def fib_hire_cost(
    hires_already_today: int,
    multiplier: float = FARM_HAND_COST_MULT,
) -> float:
    """Return the Fibonacci cost of the next HIRE order on the current day (1, 1, 2, 3, ...)."""
    n = max(0, int(hires_already_today))
    if n <= 1:
        fib = 1
    else:
        a, b = 1, 1
        for _ in range(2, n + 1):
            a, b = b, a + b
        fib = b
    return float(multiplier * fib)


def estimated_hire_batch_cost(
    starting_hires_today: int,
    count: int,
    multiplier: float = FARM_HAND_COST_MULT,
) -> float:
    """Return total cost for `count` sequential HIRE orders starting from `starting_hires_today`."""
    return sum(
        fib_hire_cost(starting_hires_today + i, multiplier=multiplier)
        for i in range(max(0, int(count)))
    )


def next_land_purchase_cost(
    farm: FarmState,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> float | None:
    """Return the next quadrant purchase price, or `None` if all quadrants are unlocked."""
    unlocked_count = len(farm.get("unlocked_quadrants", ["NW"]))
    extra_unlocked = max(0, unlocked_count - 1)
    if extra_unlocked >= len(expansion.land_purchase_prices):
        return None
    return float(expansion.land_purchase_prices[extra_unlocked])


def apply_expansion_floor(
    obs: Observation,
    hire_count: int,
    buy_land: int,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> tuple[int, int]:
    """Apply the configurable daily hiring and early land-expansion floor to capital actions."""
    player = int(obs["player"])
    farm = obs["farms"][player]

    clamped_hire = int(np.clip(int(hire_count), 0, MAX_HANDS))
    clamped_land = int(bool(buy_land))

    # Hands disappear at end of day, so enforce the daily minimum.
    clamped_hire = max(clamped_hire, min(expansion.min_daily_hands, MAX_HANDS))

    unlocked_count = len(farm.get("unlocked_quadrants", ["NW"]))
    if unlocked_count >= len(REGIONS):
        clamped_land = 0
    elif (
        int(obs["day"]) <= expansion.forced_land_last_day and unlocked_count < expansion.min_regions
    ):
        next_cost = next_land_purchase_cost(farm, expansion=expansion)
        money = float(farm.get("money", 0.0))
        if next_cost is not None and money >= next_cost + expansion.forced_land_cash_reserve:
            clamped_land = 1

    return (clamped_hire, clamped_land)


def planner_market_actions(
    obs: Observation,
    plan: FarmPlan,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> list[list[str | int]]:
    """Build budget-gated market orders: sell crops first, then buy land, hire, and buy seeds."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    money = float(farm.get("money", 0.0))
    private = obs.get("private", {})
    shed = private.get("shed", {})
    seeds = private.get("seeds", {})
    max_orders = expansion.max_orders_per_turn

    orders: list[list[str | int]] = []

    for crop in CROPS:
        amount = int(shed.get(crop, 0))
        if amount > 0:
            orders.append(["SELL", crop, amount])

    if int(obs["hour"]) != 0:
        return orders[:max_orders]

    desired_hands, want_land = apply_expansion_floor(
        obs,
        hire_count=plan.hire_count,
        buy_land=plan.buy_land,
        expansion=expansion,
    )

    spendable_money = max(0.0, money - expansion.min_cash_reserve)
    remaining_budget = spendable_money

    land_cost = next_land_purchase_cost(farm, expansion=expansion)
    if want_land and land_cost is not None and remaining_budget >= land_cost:
        orders.append(["BUY_LAND"])
        remaining_budget = max(0.0, remaining_budget - land_cost)

    current_hands = len(farm.get("hands", []))
    desired_hands = int(np.clip(desired_hands, 0, MAX_HANDS))
    hires_to_place = max(0, desired_hands - current_hands)
    hires_already_today = int(farm.get("hires_today", current_hands))
    hires_placed = 0

    for hire_i in range(hires_to_place):
        hire_cost = fib_hire_cost(
            hires_already_today + hire_i,
            multiplier=expansion.farm_hand_cost_mult,
        )
        if remaining_budget < hire_cost or len(orders) >= max_orders:
            break
        orders.append(["HIRE"])
        remaining_budget -= hire_cost
        hires_placed += 1

    seed_budget = min(remaining_budget, spendable_money * expansion.max_seed_spend_fraction)
    remaining_seed_budget = seed_budget

    desired: Counter[int] = Counter()
    actual_workers = min(MAX_WORKERS, 1 + current_hands + hires_placed)
    for i in range(actual_workers):
        role = ROLES[plan.roles[i]]
        if role not in ("PLANT", "MAINTAIN"):
            continue
        if plan.target_values[i] <= 0:
            continue
        desired[plan.crops[i]] += 1

    for crop_i, worker_count in desired.items():
        crop = CROPS[crop_i]
        cost_per_seed = max(1.0, seed_price(obs, crop))
        target_seed_count = worker_count * 2
        missing = max(0, target_seed_count - int(seeds.get(crop, 0)))
        affordable = int(remaining_seed_budget // cost_per_seed)
        amount = min(missing, affordable)

        if amount <= 0:
            continue
        if len(orders) >= max_orders:
            break

        orders.append(["BUY_SEED", crop, int(amount)])
        remaining_seed_budget -= amount * cost_per_seed
        if remaining_seed_budget <= 0:
            break

    return orders[:max_orders]


def make_kaggle_action(
    obs: Observation,
    plan: FarmPlan,
    worker_actions: Sequence[int],
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> KaggleAction:
    """Assemble the complete Kaggriculture turn action dict for farmer, hands, and market."""
    farmer_action = worker_action_to_kaggle(worker_actions[0], obs, 0)
    hand_actions = [
        worker_action_to_kaggle(action_i, obs, i)
        for i, action_i in enumerate(worker_actions[1:], start=1)
    ]
    return {
        "farmer": farmer_action,
        "hands": hand_actions,
        "market": planner_market_actions(obs, plan, expansion=expansion),
    }
