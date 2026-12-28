"""Shared type definitions for Kaggriculture observations, plans, and records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]
Coord = tuple[int, int]

TileKind = Literal["PLANT", "WEED"]
TileValue = dict[str, Any] | str | None
Observation = Mapping[str, Any]
FarmState = Mapping[str, Any]
KaggleAction = dict[str, Any]


class CropSpec(TypedDict):
    """Static agronomic specification for a supported crop."""

    seed: int
    first_yield_day: int
    max_yield_day: int
    interval: int
    max_yield: int
    ongoing: bool


class MarketParams(TypedDict):
    """Piecewise price-curve parameters for future price estimation."""

    base: float
    T: float
    below_func: str
    below_target: float
    above_func: str
    above_target: float


class PlannerActionRecord(TypedDict):
    """Recorded capital and worker-assignment decisions for PPO updates."""

    hire: int
    land: int
    regions: list[int]
    roles: list[int]
    crops: list[int]
    legal_regions: list[bool]
    ppo_hire_active: bool
    ppo_land_active: bool


class PlannerTrajectoryRecord(TypedDict, total=False):
    """Single daily transition collected for phase-planner PPO."""

    phase: int
    state: FloatArray
    hidden: FloatArray
    action: PlannerActionRecord
    logp: float
    value: float
    start_value: float
    reward: float


class GrandTrajectoryRecord(TypedDict, total=False):
    """Single multi-day segment collected for grand-planner PPO."""

    state: FloatArray
    phase: int
    logp: float
    value: float
    start_value: float
    reward: float


class PolicySnapshot(TypedDict):
    """Detached CPU policy weights used for self-play, evaluation, and submission."""

    spatial_net: dict[str, Any]
    planners: dict[str, Any]
    grand_planner: dict[str, Any]
    worker: dict[str, Any]
    game: int | None
    global_step: int | None


class HealthCheckResult(TypedDict):
    """Summary returned by starter health checks on a frozen policy snapshot."""

    scores: list[float]
    mean_score: float
    error_matches: int
    healthy: bool


class ChallengerEvalResult(TypedDict):
    """Summary returned by head-to-head challenger vs. champion evaluation."""

    wins: int
    ties: int
    error_matches: int
    win_rate: float
    tie_rate: float
    mean_margin: float
    mean_challenger_score: float
    mean_champion_score: float
    challenger_scores: list[float]
    champion_scores: list[float]
    margins: list[float]
