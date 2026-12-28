"""Policy snapshot and full resumable training checkpoint serialization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
import torch.optim as optim

from kaggriculture_rl.models import (
    GrandPlanner,
    ModelDimensions,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
    default_model_dimensions,
    get_default_device,
)
from kaggriculture_rl.types import PolicySnapshot


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached CPU clone of `model.state_dict()`."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def make_policy_snapshot(
    spatial_net: SpatialFarmCNN,
    planners: PlannerExperts,
    grand_planner: GrandPlanner,
    worker: WorkerTransformer,
    game: int | None = None,
    global_step: int | None = None,
) -> PolicySnapshot:
    """Create a detached CPU inference snapshot for self-play, evaluation, or submission."""
    return {
        "spatial_net": cpu_state_dict(spatial_net),
        "planners": cpu_state_dict(planners),
        "grand_planner": cpu_state_dict(grand_planner),
        "worker": cpu_state_dict(worker),
        "game": game,
        "global_step": global_step,
    }


def save_policy_snapshot(path: str | Path, snapshot: PolicySnapshot) -> Path:
    """Write `snapshot` to disk, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(snapshot, target)
    return target


def load_policy_snapshot(path: str | Path) -> PolicySnapshot:
    """Load a trusted policy snapshot onto CPU.

    Note: uses `weights_only=False` for compatibility with existing checkpoints that
    store metadata fields alongside state dicts. Load only trusted files.
    """
    loaded = torch.load(Path(path), map_location="cpu", weights_only=False)
    return cast(PolicySnapshot, loaded)


def infer_snapshot_dimensions(snapshot: PolicySnapshot) -> ModelDimensions:
    """Infer network input/hidden dimensions directly from a policy snapshot's state dicts."""
    defaults = default_model_dimensions()

    spatial_sd = snapshot.get("spatial_net", {})
    planner_sd = snapshot.get("planners", {})
    grand_sd = snapshot.get("grand_planner", {})
    worker_sd = snapshot.get("worker", {})

    spatial_channels = (
        int(spatial_sd["encoder.0.weight"].shape[1])
        if "encoder.0.weight" in spatial_sd
        else defaults.spatial_channels
    )
    spatial_embed_dim = (
        int(spatial_sd["embedding_head.1.weight"].shape[0])
        if "embedding_head.1.weight" in spatial_sd
        else defaults.spatial_embed_dim
    )
    planner_state_dim = (
        int(planner_sd["experts.0.encoder.0.weight"].shape[1])
        if "experts.0.encoder.0.weight" in planner_sd
        else defaults.planner_state_dim
    )
    planner_hidden_dim = (
        int(planner_sd["experts.0.hire_head.weight"].shape[1])
        if "experts.0.hire_head.weight" in planner_sd
        else defaults.planner_hidden_dim
    )
    grand_state_dim = (
        int(grand_sd["net.0.weight"].shape[1])
        if "net.0.weight" in grand_sd
        else defaults.grand_state_dim
    )
    grand_hidden_dim = (
        int(grand_sd["net.0.weight"].shape[0])
        if "net.0.weight" in grand_sd
        else defaults.grand_hidden_dim
    )
    tile_dim = (
        int(worker_sd["tile_emb.weight"].shape[1])
        if "tile_emb.weight" in worker_sd
        else defaults.tile_dim
    )
    context_dim = (
        int(worker_sd["context_emb.weight"].shape[1])
        if "context_emb.weight" in worker_sd
        else defaults.context_dim
    )
    worker_d_model = (
        int(worker_sd["tile_emb.weight"].shape[0])
        if "tile_emb.weight" in worker_sd
        else defaults.worker_d_model
    )

    return ModelDimensions(
        planner_state_dim=planner_state_dim,
        grand_state_dim=grand_state_dim,
        context_dim=context_dim,
        tile_dim=tile_dim,
        spatial_channels=spatial_channels,
        spatial_embed_dim=spatial_embed_dim,
        planner_hidden_dim=planner_hidden_dim,
        grand_hidden_dim=grand_hidden_dim,
        worker_d_model=worker_d_model,
    )


def save_training_checkpoint(
    path: str | Path,
    game: int,
    global_step: int,
    spatial_net: SpatialFarmCNN,
    planners: PlannerExperts,
    grand_planner: GrandPlanner,
    worker: WorkerTransformer,
    target_worker: WorkerTransformer,
    spatial_opt: optim.Optimizer,
    planner_opt: optim.Optimizer,
    grand_opt: optim.Optimizer,
    worker_opt: optim.Optimizer,
    score_history: Sequence[float],
    champion_game: int | None = None,
) -> Path:
    """Save a full resumable training checkpoint (excluding the replay buffer)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    checkpoint: dict[str, Any] = {
        "game": game,
        "global_step": global_step,
        "spatial_net": spatial_net.state_dict(),
        "planners": planners.state_dict(),
        "grand_planner": grand_planner.state_dict(),
        "worker": worker.state_dict(),
        "target_worker": target_worker.state_dict(),
        "spatial_opt": spatial_opt.state_dict(),
        "planner_opt": planner_opt.state_dict(),
        "grand_opt": grand_opt.state_dict(),
        "worker_opt": worker_opt.state_dict(),
        "score_history": list(score_history),
        "champion_game": champion_game,
    }
    torch.save(checkpoint, target)
    return target


def load_training_checkpoint(
    path: str | Path,
    spatial_net: SpatialFarmCNN,
    planners: PlannerExperts,
    grand_planner: GrandPlanner,
    worker: WorkerTransformer,
    target_worker: WorkerTransformer,
    spatial_opt: optim.Optimizer,
    planner_opt: optim.Optimizer,
    grand_opt: optim.Optimizer,
    worker_opt: optim.Optimizer,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Restore model and optimizer states from a saved training checkpoint."""
    map_device = get_default_device(device)
    checkpoint = cast(
        dict[str, Any],
        torch.load(Path(path), map_location=map_device, weights_only=False),
    )

    spatial_net.load_state_dict(checkpoint["spatial_net"])
    planners.load_state_dict(checkpoint["planners"])
    grand_planner.load_state_dict(checkpoint["grand_planner"])
    worker.load_state_dict(checkpoint["worker"])
    target_worker.load_state_dict(checkpoint["target_worker"])

    spatial_opt.load_state_dict(checkpoint["spatial_opt"])
    planner_opt.load_state_dict(checkpoint["planner_opt"])
    grand_opt.load_state_dict(checkpoint["grand_opt"])
    worker_opt.load_state_dict(checkpoint["worker_opt"])

    return checkpoint
