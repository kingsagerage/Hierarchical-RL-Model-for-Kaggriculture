"""Board geometry, coordinate utilities, and farm-state accessors."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import MAX_WORKERS, REGIONS, SHED_ACCESS
from kaggriculture_rl.types import Coord, FarmState, FloatArray


def one_hot(index: int, size: int) -> FloatArray:
    """Return a float32 one-hot vector of length `size`."""
    vec = np.zeros(size, dtype=np.float32)
    if 0 <= index < size:
        vec[index] = 1.0
    return vec


def manhattan(a: Coord, b: Coord) -> int:
    """Return Manhattan (L1) distance between two board coordinates."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def quadrant_index(x: int, y: int) -> int:
    """Map board coordinates `(x, y)` to a quadrant index (0=NW, 1=NE, 2=SW, 3=SE)."""
    if x < 5 and y < 5:
        return 0
    if x >= 5 and y < 5:
        return 1
    if x < 5 and y >= 5:
        return 2
    return 3


def get_worker_pos(farm: FarmState, worker_idx: int) -> Coord:
    """Return `(x, y)` for the farmer (`worker_idx == 0`) or a hired hand.

    For unspawned future worker slots, returns a shed-access tile as a spawn proxy.
    """
    if worker_idx == 0:
        fx, fy = farm["farmer"]
        return (int(fx), int(fy))

    hands = farm.get("hands", [])
    if worker_idx - 1 < len(hands):
        hx, hy = hands[worker_idx - 1]
        return (int(hx), int(hy))

    return SHED_ACCESS[(worker_idx - 1) % len(SHED_ACCESS)]


def active_worker_count(farm: FarmState) -> int:
    """Return the number of currently active workers, capped at `MAX_WORKERS`."""
    return min(MAX_WORKERS, 1 + len(farm.get("hands", [])))


def is_shed_access(x: int, y: int) -> bool:
    """Return True if `(x, y)` is one of the four central shed-access tiles."""
    return (x, y) in SHED_ACCESS


def nearest_shed_distance(x: int, y: int) -> int:
    """Return Manhattan distance from `(x, y)` to the closest shed-access tile."""
    return min(manhattan((x, y), shed) for shed in SHED_ACCESS)


def region_is_unlocked(farm: FarmState, region_idx: int) -> bool:
    """Return True if `REGIONS[region_idx]` is currently unlocked on `farm`."""
    return REGIONS[region_idx] in farm.get("unlocked_quadrants", [])
