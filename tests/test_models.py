"""Unit tests for PyTorch model architectures and tensor shapes."""

from __future__ import annotations

import torch

from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROPS,
    MAX_HANDS,
    MAX_WORKERS,
    NUM_PHASES,
    REGIONS,
    ROLES,
    SPATIAL_CHANNELS,
    SPATIAL_EMBED_DIM,
    WORKER_ACTIONS,
)
from kaggriculture_rl.models import (
    FarmPlanner,
    GrandPlanner,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
    default_model_dimensions,
)


def test_default_model_dimensions() -> None:
    dims = default_model_dimensions()
    assert dims.planner_state_dim == 182
    assert dims.grand_state_dim == 29
    assert dims.context_dim == 289
    assert dims.tile_dim == 18


def test_spatial_farm_cnn_forward_shapes() -> None:
    net = SpatialFarmCNN()
    board = torch.zeros(2, SPATIAL_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    embedding, plant_logits = net(board)
    assert embedding.shape == (2, SPATIAL_EMBED_DIM)
    assert plant_logits.shape == (2, len(CROPS), BOARD_SIZE, BOARD_SIZE)


def test_planner_experts_and_grand_planner_forward_shapes() -> None:
    dims = default_model_dimensions()
    experts = PlannerExperts(dims.planner_state_dim, hidden=dims.planner_hidden_dim)
    assert len(experts.experts) == NUM_PHASES

    planner = experts.get(0)
    assert isinstance(planner, FarmPlanner)
    state = torch.zeros(3, dims.planner_state_dim)
    hidden = planner.initial_hidden(batch=3)
    out = planner(state, hidden)

    assert out["hidden"].shape == (3, dims.planner_hidden_dim)
    assert out["hire"].shape == (3, MAX_HANDS + 1)
    assert out["land"].shape == (3, 2)
    assert out["regions"].shape == (3, MAX_WORKERS, len(REGIONS))
    assert out["roles"].shape == (3, MAX_WORKERS, len(ROLES))
    assert out["crops"].shape == (3, MAX_WORKERS, len(CROPS))
    assert out["value"].shape == (3, 1)

    grand = GrandPlanner(dims.grand_state_dim)
    grand_out = grand(torch.zeros(3, dims.grand_state_dim))
    assert grand_out["phase_logits"].shape == (3, NUM_PHASES)
    assert grand_out["value"].shape == (3, 1)


def test_worker_transformer_forward_shapes() -> None:
    dims = default_model_dimensions()
    worker = WorkerTransformer(dims.tile_dim, dims.context_dim)
    tiles = torch.zeros(5, 25, dims.tile_dim)
    context = torch.zeros(5, dims.context_dim)
    q_values = worker(tiles, context)
    assert q_values.shape == (5, len(WORKER_ACTIONS))
