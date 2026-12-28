"""Unit tests for board geometry and worker-position helpers."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import SHED_ACCESS
from kaggriculture_rl.geometry import (
    active_worker_count,
    get_worker_pos,
    is_shed_access,
    manhattan,
    nearest_shed_distance,
    one_hot,
    quadrant_index,
    region_is_unlocked,
)


def test_one_hot_valid_and_out_of_range() -> None:
    vec = one_hot(2, 5)
    assert vec.dtype == np.float32
    assert vec.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0]
    assert one_hot(-1, 4).sum() == 0.0
    assert one_hot(4, 4).sum() == 0.0


def test_manhattan_and_quadrant_index() -> None:
    assert manhattan((1, 2), (4, 6)) == 7
    assert quadrant_index(0, 0) == 0
    assert quadrant_index(4, 4) == 0
    assert quadrant_index(5, 0) == 1
    assert quadrant_index(0, 5) == 2
    assert quadrant_index(9, 9) == 3


def test_worker_pos_and_active_count() -> None:
    farm = {
        "farmer": [1, 3],
        "hands": [[4, 4], [2, 1]],
        "unlocked_quadrants": ["NW", "NE"],
    }
    assert get_worker_pos(farm, 0) == (1, 3)
    assert get_worker_pos(farm, 1) == (4, 4)
    assert get_worker_pos(farm, 2) == (2, 1)
    # Unspawned slot falls back to shed access proxy.
    assert get_worker_pos(farm, 3) == SHED_ACCESS[2]
    assert active_worker_count(farm) == 3
    assert region_is_unlocked(farm, 0) is True
    assert region_is_unlocked(farm, 1) is True
    assert region_is_unlocked(farm, 2) is False


def test_shed_access_and_distance() -> None:
    for coord in SHED_ACCESS:
        assert is_shed_access(*coord) is True
        assert nearest_shed_distance(*coord) == 0
    assert is_shed_access(0, 0) is False
    assert nearest_shed_distance(0, 0) == 8
