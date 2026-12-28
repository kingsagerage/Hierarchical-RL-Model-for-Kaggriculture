"""PyTorch neural network architectures for the hierarchical RL agent.

Layer names and parameter shapes match the original 30-day expansion v2 notebook
checkpoints so existing `.pt` snapshots and training checkpoints load directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from kaggriculture_rl.config import (
    BOARD_SIZE,
    CROPS,
    MAX_HANDS,
    MAX_WORKERS,
    NUM_PHASES,
    REGIONS,
    ROLES,
    SHOPS,
    SPATIAL_CHANNELS,
    SPATIAL_EMBED_DIM,
    WORKER_ACTIONS,
    WORKER_TILE_DIM,
)


def get_default_device(device: torch.device | str | None = None) -> torch.device:
    """Resolve an explicit device or default to CUDA when available, otherwise CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_device(module: nn.Module, override: torch.device | str | None = None) -> torch.device:
    """Return `override` if provided, otherwise the device of `module`'s first parameter."""
    if override is not None:
        return torch.device(override)
    first_param = next(module.parameters(), None)
    if first_param is not None:
        return first_param.device
    return get_default_device()


@dataclass(frozen=True)
class ModelDimensions:
    """Feature and embedding dimensions shared across the four neural modules."""

    planner_state_dim: int
    grand_state_dim: int
    context_dim: int
    tile_dim: int = WORKER_TILE_DIM
    spatial_channels: int = SPATIAL_CHANNELS
    spatial_embed_dim: int = SPATIAL_EMBED_DIM
    planner_hidden_dim: int = 256
    grand_hidden_dim: int = 128
    worker_d_model: int = 128


def default_model_dimensions(
    planner_hidden_dim: int = 256,
    grand_hidden_dim: int = 128,
    worker_d_model: int = 128,
    spatial_embed_dim: int = SPATIAL_EMBED_DIM,
) -> ModelDimensions:
    """Compute exact feature dimensions matching the encoders in `encoding.py`.

    Defaults produce:
      - `planner_state_dim = 182`
      - `grand_state_dim = 29`
      - `context_dim = 289`
      - `tile_dim = 18`
    """
    num_crops = len(CROPS)
    num_regions = len(REGIONS)
    num_roles = len(ROLES)
    num_shops = len(SHOPS)

    board_summary_dim = 5 + num_crops
    crop_value_dim = 2 * num_crops

    planner_state_dim = (
        5 + num_regions + 3 * num_crops + 2 * board_summary_dim + crop_value_dim + spatial_embed_dim
    )
    grand_state_dim = 6 + num_shops + num_crops + crop_value_dim
    context_dim = planner_hidden_dim + num_regions + num_roles + num_crops + 9 + 2 * num_crops

    return ModelDimensions(
        planner_state_dim=planner_state_dim,
        grand_state_dim=grand_state_dim,
        context_dim=context_dim,
        tile_dim=WORKER_TILE_DIM,
        spatial_channels=SPATIAL_CHANNELS,
        spatial_embed_dim=spatial_embed_dim,
        planner_hidden_dim=planner_hidden_dim,
        grand_hidden_dim=grand_hidden_dim,
        worker_d_model=worker_d_model,
    )


class SpatialFarmCNN(nn.Module):
    """Spatial encoder producing a 128-dim board embedding and 5 crop-logit maps."""

    def __init__(
        self,
        in_channels: int = SPATIAL_CHANNELS,
        embedding_dim: int = SPATIAL_EMBED_DIM,
        num_crops: int = len(CROPS),
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Flatten rather than average pooling so exact board geometry survives.
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * BOARD_SIZE * BOARD_SIZE, embedding_dim),
            nn.ReLU(),
        )
        self.plant_head = nn.Conv2d(64, num_crops, kernel_size=1)

    def forward(self, board: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(board)
        embedding = self.embedding_head(features)
        plant_logits = self.plant_head(features)
        return embedding, plant_logits


class FarmPlanner(nn.Module):
    """Recurrent GRU planner emitting daily capital and per-worker strategic heads."""

    def __init__(self, state_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
        )
        self.gru = nn.GRUCell(256, hidden_dim)

        self.hire_head = nn.Linear(hidden_dim, MAX_HANDS + 1)
        self.land_head = nn.Linear(hidden_dim, 2)
        self.region_head = nn.Linear(hidden_dim, MAX_WORKERS * len(REGIONS))
        self.role_head = nn.Linear(hidden_dim, MAX_WORKERS * len(ROLES))
        self.crop_head = nn.Linear(hidden_dim, MAX_WORKERS * len(CROPS))
        self.value_head = nn.Linear(hidden_dim, 1)

    def initial_hidden(
        self,
        batch: int = 1,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        """Create a zero-initialized GRU hidden state on the module's device."""
        target_device = model_device(self, device)
        return torch.zeros(batch, self.hidden_dim, device=target_device)

    def forward(
        self,
        state: torch.Tensor,
        hidden: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z = self.encoder(state)
        next_hidden = self.gru(z, hidden)
        batch_size = state.shape[0]
        return {
            "hidden": next_hidden,
            "hire": self.hire_head(next_hidden),
            "land": self.land_head(next_hidden),
            "regions": self.region_head(next_hidden).view(batch_size, MAX_WORKERS, len(REGIONS)),
            "roles": self.role_head(next_hidden).view(batch_size, MAX_WORKERS, len(ROLES)),
            "crops": self.crop_head(next_hidden).view(batch_size, MAX_WORKERS, len(CROPS)),
            "value": self.value_head(next_hidden),
        }


class PlannerExperts(nn.Module):
    """Collection of `NUM_PHASES` latent phase-specific `FarmPlanner` experts."""

    def __init__(
        self,
        planner_state_dim: int,
        hidden: int = 256,
        num_phases: int = NUM_PHASES,
    ) -> None:
        super().__init__()
        self.experts = nn.ModuleList(
            [FarmPlanner(planner_state_dim, hidden_dim=hidden) for _ in range(num_phases)]
        )

    def get(self, phase: int) -> FarmPlanner:
        """Return the `FarmPlanner` expert for `phase`."""
        expert = self.experts[phase]
        assert isinstance(expert, FarmPlanner)
        return expert


class GrandPlanner(nn.Module):
    """High-level strategic phase selector choosing among latent planner experts."""

    def __init__(
        self,
        state_dim: int,
        hidden: int = 128,
        num_phases: int = NUM_PHASES,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.phase_head = nn.Linear(hidden, num_phases)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.net(state)
        return {
            "phase_logits": self.phase_head(z),
            "value": self.value_head(z),
        }


class WorkerTransformer(nn.Module):
    """Shared transformer Q-network over 25 region-tile tokens and 1 worker-context token."""

    def __init__(
        self,
        tile_dim: int,
        context_dim: int,
        d_model: int = 128,
    ) -> None:
        super().__init__()
        self.tile_emb = nn.Linear(tile_dim, d_model)
        self.context_emb = nn.Linear(context_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, 26, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=512,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=3,
            enable_nested_tensor=False,
        )
        self.q_head = nn.Linear(d_model, len(WORKER_ACTIONS))

    def forward(self, tiles: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch_size = tiles.shape[0]
        tile_tokens = self.tile_emb(tiles)
        cls_token = self.cls.expand(batch_size, -1, -1) + self.context_emb(context).unsqueeze(1)
        x = torch.cat([cls_token, tile_tokens], dim=1)
        x = self.transformer(x + self.pos)
        out: torch.Tensor = self.q_head(x[:, 0])
        return out
