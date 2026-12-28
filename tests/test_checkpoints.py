"""Unit tests for policy snapshot and training checkpoint serialization."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.optim as optim

from kaggriculture_rl.checkpoints import (
    infer_snapshot_dimensions,
    load_policy_snapshot,
    load_training_checkpoint,
    make_policy_snapshot,
    save_policy_snapshot,
    save_training_checkpoint,
)
from kaggriculture_rl.models import (
    GrandPlanner,
    ModelDimensions,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
)
from kaggriculture_rl.types import PolicySnapshot


def test_policy_snapshot_roundtrip_and_dimension_inference(
    tmp_path: Path,
    cpu_snapshot: PolicySnapshot,
    model_dims: ModelDimensions,
) -> None:
    snap_path = tmp_path / "champions" / "champion_latest.pt"
    save_policy_snapshot(snap_path, cpu_snapshot)
    loaded = load_policy_snapshot(snap_path)

    assert loaded["game"] == 100
    assert loaded["global_step"] == 72_000
    assert infer_snapshot_dimensions(loaded) == model_dims

    for key in ("spatial_net", "planners", "grand_planner", "worker"):
        assert set(loaded[key].keys()) == set(cpu_snapshot[key].keys())


def test_training_checkpoint_roundtrip(
    tmp_path: Path,
    model_dims: ModelDimensions,
) -> None:
    spatial = SpatialFarmCNN()
    planners = PlannerExperts(model_dims.planner_state_dim, hidden=model_dims.planner_hidden_dim)
    grand = GrandPlanner(model_dims.grand_state_dim, hidden=model_dims.grand_hidden_dim)
    worker = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)
    target_worker = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)
    target_worker.load_state_dict(worker.state_dict())

    spatial_opt = optim.Adam(spatial.parameters(), lr=1e-4)
    planner_opt = optim.Adam(planners.parameters(), lr=1e-4)
    grand_opt = optim.Adam(grand.parameters(), lr=1e-4)
    worker_opt = optim.Adam(worker.parameters(), lr=5e-4)

    ckpt_path = tmp_path / "checkpoints" / "latest.pt"
    save_training_checkpoint(
        ckpt_path,
        game=24,
        global_step=18_000,
        spatial_net=spatial,
        planners=planners,
        grand_planner=grand,
        worker=worker,
        target_worker=target_worker,
        spatial_opt=spatial_opt,
        planner_opt=planner_opt,
        grand_opt=grand_opt,
        worker_opt=worker_opt,
        score_history=[120.0, -40.0, 500.0],
        champion_game=100,
    )

    spatial2 = SpatialFarmCNN()
    planners2 = PlannerExperts(model_dims.planner_state_dim, hidden=model_dims.planner_hidden_dim)
    grand2 = GrandPlanner(model_dims.grand_state_dim, hidden=model_dims.grand_hidden_dim)
    worker2 = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)
    target_worker2 = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)

    restored = load_training_checkpoint(
        ckpt_path,
        spatial2,
        planners2,
        grand2,
        worker2,
        target_worker2,
        optim.Adam(spatial2.parameters(), lr=1e-4),
        optim.Adam(planners2.parameters(), lr=1e-4),
        optim.Adam(grand2.parameters(), lr=1e-4),
        optim.Adam(worker2.parameters(), lr=5e-4),
        device="cpu",
    )

    assert restored["game"] == 24
    assert restored["global_step"] == 18_000
    assert restored["score_history"] == [120.0, -40.0, 500.0]
    assert restored["champion_game"] == 100

    snap_orig = make_policy_snapshot(spatial, planners, grand, worker)
    snap_rest = make_policy_snapshot(spatial2, planners2, grand2, worker2)
    for key in snap_orig["worker"]:
        assert torch.equal(snap_orig["worker"][key], snap_rest["worker"][key])
