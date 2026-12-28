"""Daily planning structures, spatial target selection, and policy sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributions import Categorical

from kaggriculture_rl.actions import apply_expansion_floor
from kaggriculture_rl.config import (
    CROP_SPECS,
    CROPS,
    DEFAULT_EXPANSION_CONFIG,
    INVALID_PLANT_VALUE,
    MAX_WORKERS,
    REGION_BOUNDS,
    REGIONS,
    ROLES,
    SHED_ACCESS,
    ExpansionConfig,
)
from kaggriculture_rl.encoding import encode_grand_state
from kaggriculture_rl.geometry import (
    get_worker_pos,
    manhattan,
    quadrant_index,
    region_is_unlocked,
)
from kaggriculture_rl.models import GrandPlanner, model_device
from kaggriculture_rl.types import FloatArray, Observation, PlannerActionRecord


@dataclass
class FarmPlan:
    """Daily strategic plan assigning capital actions and per-worker targets."""

    hire_count: int
    buy_land: int
    regions: list[int]
    roles: list[int]
    crops: list[int]
    target_x: list[int]
    target_y: list[int]
    target_values: list[float]


def _standardize(values: Sequence[float]) -> FloatArray:
    arr = np.asarray(values, dtype=np.float32)
    standardized: FloatArray = np.asarray((arr - arr.mean()) / (arr.std() + 1e-6), dtype=np.float32)
    return standardized


def choose_phase(
    grand_planner: GrandPlanner,
    obs: Observation,
    value_maps: FloatArray,
    deterministic: bool = False,
    device: torch.device | str | None = None,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Select a latent phase expert using `grand_planner`."""
    target_device = model_device(grand_planner, device)
    state = torch.tensor(
        encode_grand_state(obs, value_maps),
        dtype=torch.float32,
        device=target_device,
    )[None]
    out = grand_planner(state)
    dist = Categorical(logits=out["phase_logits"])
    phase = out["phase_logits"].argmax(dim=-1) if deterministic else dist.sample()
    return (int(phase.item()), dist.log_prob(phase), out["value"])


def best_plant_target(
    obs: Observation,
    region_idx: int,
    crop_idx: int,
    plant_logits: FloatArray,
    value_maps: FloatArray,
    cnn_weight: float = 0.50,
) -> tuple[int, int, float] | None:
    """Pick the best empty tile in `region_idx` for `crop_idx` by blending economics and CNN."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    x0, x1, y0, y1 = REGION_BOUNDS[region_idx]
    threshold = INVALID_PLANT_VALUE / 2.0

    candidates: list[tuple[int, int, float, float]] = []
    for y in range(y0, y1):
        for x in range(x0, x1):
            if farm["tiles"][y][x] is not None:
                continue
            value = float(value_maps[crop_idx, y, x])
            if value <= threshold:
                continue
            candidates.append((x, y, value, float(plant_logits[crop_idx, y, x])))

    if not candidates:
        return None

    heuristic_scores = _standardize([item[2] for item in candidates])
    cnn_scores = _standardize([item[3] for item in candidates])
    combined = (1.0 - cnn_weight) * heuristic_scores + cnn_weight * cnn_scores
    best_i = int(np.argmax(combined))
    x, y, value, _ = candidates[best_i]
    return (x, y, float(value))


def role_target(
    obs: Observation,
    worker_idx: int,
    region_idx: int,
    role_idx: int,
    crop_idx: int,
    plant_logits: FloatArray,
    value_maps: FloatArray,
    cnn_weight: float,
) -> tuple[int, int, float]:
    """Resolve a concrete `(x, y, target_value)` tile for a worker given its role and region."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    wx, wy = get_worker_pos(farm, worker_idx)
    role = ROLES[role_idx]
    prices = obs.get("market", {}).get("prices", {})
    day = int(obs["day"])

    inventories = obs.get("private", {}).get("inventories", [])
    inventory = inventories[worker_idx] if worker_idx < len(inventories) else {}
    if sum(inventory.values()) > 0:
        tx, ty = min(SHED_ACCESS, key=lambda pos: manhattan((wx, wy), pos))
        return (tx, ty, 0.0)

    x0, x1, y0, y1 = REGION_BOUNDS[region_idx]

    harvestable: list[tuple[int, int, float]] = []
    unwatered: list[tuple[int, int, float]] = []
    weeds: list[tuple[int, int, float]] = []

    for y in range(y0, y1):
        for x in range(x0, x1):
            tile = farm["tiles"][y][x]
            if not isinstance(tile, dict):
                continue

            kind = tile.get("kind")
            if kind == "WEED":
                weeds.append((x, y, 0.0))
                continue
            if kind != "PLANT":
                continue

            crop = tile.get("crop")
            if isinstance(crop, str) and crop in CROPS:
                age = day - int(tile.get("planted_day", day))
                yield_units = float(tile.get("yield_units", 0))
                if yield_units > 0 and age >= CROP_SPECS[crop]["first_yield_day"]:
                    harvestable.append((x, y, yield_units * float(prices.get(crop, 0))))

            if not tile.get("watered_today", False):
                crop_price = float(prices.get(crop, 0)) if isinstance(crop, str) else 0.0
                unwatered.append((x, y, crop_price))

    if role in ("HARVEST", "MAINTAIN") and harvestable:
        return max(
            harvestable, key=lambda item: item[2] - 2 * manhattan((wx, wy), (item[0], item[1]))
        )

    if role in ("WATER", "MAINTAIN") and unwatered:
        return max(unwatered, key=lambda item: item[2] - manhattan((wx, wy), (item[0], item[1])))

    if role == "CLEAR" and weeds:
        return min(weeds, key=lambda item: manhattan((wx, wy), (item[0], item[1])))

    target = best_plant_target(obs, region_idx, crop_idx, plant_logits, value_maps, cnn_weight)
    if target is not None:
        return target

    return (wx, wy, 0.0)


def select_spatial_targets(
    obs: Observation,
    regions: Sequence[int],
    roles: Sequence[int],
    crops: Sequence[int],
    plant_logits: FloatArray,
    value_maps: FloatArray,
    cnn_weight: float,
) -> tuple[list[int], list[int], list[float]]:
    """Compute target `(x, y, value)` lists across all `MAX_WORKERS` worker slots."""
    target_x: list[int] = []
    target_y: list[int] = []
    target_values: list[float] = []

    for worker_idx in range(MAX_WORKERS):
        tx, ty, value = role_target(
            obs,
            worker_idx,
            regions[worker_idx],
            roles[worker_idx],
            crops[worker_idx],
            plant_logits,
            value_maps,
            cnn_weight,
        )
        target_x.append(int(tx))
        target_y.append(int(ty))
        target_values.append(float(value))

    return (target_x, target_y, target_values)


def heuristic_warmup_plan(
    obs: Observation,
    plant_logits: FloatArray,
    value_maps: FloatArray,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> FarmPlan:
    """Create a heuristic daily plan used during worker/spatial warm-up games."""
    player = int(obs["player"])
    farm = obs["farms"][player]
    threshold = INVALID_PLANT_VALUE / 2.0

    regions: list[int] = []
    crops: list[int] = []
    roles: list[int] = []
    maintain_idx = ROLES.index("MAINTAIN")

    for worker_idx in range(MAX_WORKERS):
        wx, wy = get_worker_pos(farm, worker_idx)
        region = quadrant_index(wx, wy)
        if not region_is_unlocked(farm, region):
            region = 0
        regions.append(region)

        x0, x1, y0, y1 = REGION_BOUNDS[region]
        crop_scores: list[float] = []
        for crop_i in range(len(CROPS)):
            values = value_maps[crop_i, y0:y1, x0:x1].reshape(-1)
            valid = values[values > threshold]
            crop_scores.append(float(np.max(valid)) if len(valid) > 0 else -1e9)

        crops.append(int(np.argmax(crop_scores)))
        roles.append(maintain_idx)

    target_x, target_y, target_values = select_spatial_targets(
        obs, regions, roles, crops, plant_logits, value_maps, cnn_weight=0.0
    )
    hire_count, buy_land = apply_expansion_floor(obs, hire_count=0, buy_land=0, expansion=expansion)

    return FarmPlan(
        hire_count=hire_count,
        buy_land=buy_land,
        regions=regions,
        roles=roles,
        crops=crops,
        target_x=target_x,
        target_y=target_y,
        target_values=target_values,
    )


def sample_plan_train(
    out: Mapping[str, torch.Tensor],
    obs: Observation,
    plant_logits: FloatArray,
    value_maps: FloatArray,
    cnn_weight: float,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> tuple[FarmPlan, PlannerActionRecord, float, float]:
    """Sample a stochastic daily plan for PPO training with forced-expansion bookkeeping.

    Components overridden by `apply_expansion_floor` are flagged (`ppo_hire_active` /
    `ppo_land_active = False`) so `train_planner` routes them to supervised cross-entropy
    instead of an invalid importance ratio.
    """
    target_device = out["hire"].device

    def _sample(logits: torch.Tensor, name: str) -> tuple[torch.Tensor, Categorical]:
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite {name} logits before sampling. "
                "The planner weights or inputs have already become unstable."
            )
        dist = Categorical(logits=logits)
        return dist.sample(), dist

    raw_hire, d_hire = _sample(out["hire"], "hire")
    raw_land, d_land = _sample(out["land"], "land")

    raw_hire_i = int(raw_hire[0].item())
    raw_land_i = int(raw_land[0].item())
    final_hire, final_land = apply_expansion_floor(
        obs, hire_count=raw_hire_i, buy_land=raw_land_i, expansion=expansion
    )

    ppo_hire_active = final_hire == raw_hire_i
    ppo_land_active = final_land == raw_land_i

    hire = torch.full_like(raw_hire, final_hire)
    land = torch.full_like(raw_land, final_land)

    lp_hire = (
        d_hire.log_prob(hire) if ppo_hire_active else torch.zeros_like(d_hire.log_prob(raw_hire))
    )
    lp_land = (
        d_land.log_prob(land) if ppo_land_active else torch.zeros_like(d_land.log_prob(raw_land))
    )

    player = int(obs["player"])
    farm = obs["farms"][player]
    unlocked = farm.get("unlocked_quadrants", ["NW"])

    legal_regions = torch.tensor(
        [region in unlocked for region in REGIONS],
        dtype=torch.bool,
        device=target_device,
    )
    if not legal_regions.any():
        legal_regions[0] = True

    region_logits = out["regions"].clone()
    region_logits[:, :, ~legal_regions] = -1e9

    regions, d_regions = _sample(region_logits, "region")
    roles, d_roles = _sample(out["roles"], "role")
    crops, d_crops = _sample(out["crops"], "crop")

    logp = (
        lp_hire
        + lp_land
        + d_regions.log_prob(regions).sum(dim=-1)
        + d_roles.log_prob(roles).sum(dim=-1)
        + d_crops.log_prob(crops).sum(dim=-1)
    )

    regions_list: list[int] = [int(v) for v in regions[0].tolist()]
    roles_list: list[int] = [int(v) for v in roles[0].tolist()]
    crops_list: list[int] = [int(v) for v in crops[0].tolist()]

    target_x, target_y, target_values = select_spatial_targets(
        obs, regions_list, roles_list, crops_list, plant_logits, value_maps, cnn_weight
    )

    actions: PlannerActionRecord = {
        "hire": int(hire[0].item()),
        "land": int(land[0].item()),
        "regions": regions_list,
        "roles": roles_list,
        "crops": crops_list,
        "legal_regions": [bool(v) for v in legal_regions.detach().cpu().tolist()],
        "ppo_hire_active": bool(ppo_hire_active),
        "ppo_land_active": bool(ppo_land_active),
    }

    plan = FarmPlan(
        hire_count=actions["hire"],
        buy_land=actions["land"],
        regions=regions_list,
        roles=roles_list,
        crops=crops_list,
        target_x=target_x,
        target_y=target_y,
        target_values=target_values,
    )

    value_scalar = out["value"][0, 0]
    if not torch.isfinite(logp).all() or not torch.isfinite(value_scalar):
        raise FloatingPointError("Planner produced a non-finite log-probability or value estimate.")

    return (plan, actions, float(logp.item()), float(value_scalar.item()))


def deterministic_plan(
    out: Mapping[str, torch.Tensor],
    obs: Observation,
    plant_logits: FloatArray,
    value_maps: FloatArray,
    cnn_weight: float = 0.85,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> FarmPlan:
    """Create a greedy argmax daily plan from planner outputs with the expansion floor applied."""
    player = int(obs["player"])
    farm = obs["farms"][player]

    hire = int(out["hire"].argmax(-1)[0].item())
    land = int(out["land"].argmax(-1)[0].item())
    hire, land = apply_expansion_floor(obs, hire_count=hire, buy_land=land, expansion=expansion)

    unlocked = farm.get("unlocked_quadrants", ["NW"])
    legal_regions = np.asarray([region in unlocked for region in REGIONS], dtype=bool)
    if not legal_regions.any():
        legal_regions[0] = True

    region_logits = out["regions"][0].detach().cpu().numpy().copy()
    region_logits[:, ~legal_regions] = -1e9

    regions: list[int] = [int(v) for v in region_logits.argmax(axis=1).tolist()]
    roles: list[int] = [int(v) for v in out["roles"][0].argmax(-1).tolist()]
    crops: list[int] = [int(v) for v in out["crops"][0].argmax(-1).tolist()]

    target_x, target_y, target_values = select_spatial_targets(
        obs, regions, roles, crops, plant_logits, value_maps, cnn_weight
    )

    return FarmPlan(
        hire_count=hire,
        buy_land=land,
        regions=regions,
        roles=roles,
        crops=crops,
        target_x=target_x,
        target_y=target_y,
        target_values=target_values,
    )
