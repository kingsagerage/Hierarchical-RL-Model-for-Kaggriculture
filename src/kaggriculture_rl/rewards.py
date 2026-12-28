"""Shaped per-turn worker rewards and terminal episode reward."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import CROPS, WORKER_ACTIONS
from kaggriculture_rl.economics import liquid_wealth
from kaggriculture_rl.geometry import get_worker_pos, manhattan
from kaggriculture_rl.planning import FarmPlan
from kaggriculture_rl.types import Observation


def terminal_game_reward(my_score: float, opponent_score: float) -> float:
    """Compute bounded terminal cash-margin signal: `10 * tanh((my - opp) / 5000)`."""
    return float(10.0 * np.tanh((my_score - opponent_score) / 5000.0))


def worker_reward(
    obs: Observation,
    next_obs: Observation,
    plan: FarmPlan,
    worker_idx: int,
    action_idx: int,
) -> float:
    """Compute shaped per-step reward for `worker_idx` executing `action_idx`."""
    player = int(obs["player"])
    before = obs["farms"][player]
    after = next_obs["farms"][player]

    old_x, old_y = get_worker_pos(before, worker_idx)
    new_x, new_y = get_worker_pos(after, worker_idx)
    tx = plan.target_x[worker_idx]
    ty = plan.target_y[worker_idx]
    crop_goal = CROPS[plan.crops[worker_idx]]
    op, arg = WORKER_ACTIONS[action_idx]

    reward = -0.005

    if op in ("NORTH", "SOUTH", "EAST", "WEST"):
        old_distance = manhattan((old_x, old_y), (tx, ty))
        new_distance = manhattan((new_x, new_y), (tx, ty))
        reward += 0.05 * (old_distance - new_distance)

    elif op == "PLANT":
        new_tile = after["tiles"][old_y][old_x]
        successful = (
            isinstance(new_tile, dict)
            and new_tile.get("kind") == "PLANT"
            and new_tile.get("crop") == arg
        )
        if successful:
            reward += 0.30
            if arg == crop_goal:
                reward += 0.50
            if old_x == tx and old_y == ty:
                reward += 1.00

    elif op == "WATER":
        old_tile = before["tiles"][old_y][old_x]
        new_tile = after["tiles"][old_y][old_x]
        if (
            isinstance(old_tile, dict)
            and isinstance(new_tile, dict)
            and not old_tile.get("watered_today", False)
            and new_tile.get("watered_today", False)
        ):
            reward += 0.50

    elif op == "HARVEST":
        old_tile = before["tiles"][old_y][old_x]
        new_tile = after["tiles"][old_y][old_x]
        old_yield = float(old_tile.get("yield_units", 0)) if isinstance(old_tile, dict) else 0.0
        new_yield = float(new_tile.get("yield_units", 0)) if isinstance(new_tile, dict) else 0.0
        if new_yield < old_yield or new_tile is None:
            reward += 1.00
            crop = old_tile.get("crop") if isinstance(old_tile, dict) else None
            if isinstance(crop, str) and crop in CROPS:
                price = float(obs.get("market", {}).get("prices", {}).get(crop, 0))
                reward += 0.002 * old_yield * price

    elif op == "DIG":
        old_tile = before["tiles"][old_y][old_x]
        new_tile = after["tiles"][old_y][old_x]
        if isinstance(old_tile, dict) and old_tile.get("kind") == "WEED" and new_tile is None:
            reward += 0.30

    elif op == "PLACE":
        before_inv = obs.get("private", {}).get("inventories", [])
        after_inv = next_obs.get("private", {}).get("inventories", [])
        before_amount = sum(before_inv[worker_idx].values()) if worker_idx < len(before_inv) else 0
        after_amount = sum(after_inv[worker_idx].values()) if worker_idx < len(after_inv) else 0
        before_shed = sum(obs.get("private", {}).get("shed", {}).values())
        after_shed = sum(next_obs.get("private", {}).get("shed", {}).values())

        if after_amount < before_amount and after_shed > before_shed:
            reward += 0.80

    elif op == "PASS":
        reward -= 0.01

    economic_delta = liquid_wealth(next_obs) - liquid_wealth(obs)
    reward += 0.02 * float(np.tanh(economic_delta / 100.0))

    return float(reward)
