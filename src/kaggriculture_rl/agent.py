"""Inference-only frozen hierarchical agent for self-play, evaluation, and submissions."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from kaggriculture_rl.actions import make_kaggle_action
from kaggriculture_rl.adapter import ArenaAdapter
from kaggriculture_rl.checkpoints import infer_snapshot_dimensions, load_policy_snapshot
from kaggriculture_rl.config import (
    DEFAULT_EXPANSION_CONFIG,
    NUM_PHASES,
    TURNS_PER_DAY,
    ExpansionConfig,
)
from kaggriculture_rl.economics import build_long_term_value_maps
from kaggriculture_rl.encoding import encode_planner_state, make_worker_batch
from kaggriculture_rl.models import (
    GrandPlanner,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
    get_default_device,
)
from kaggriculture_rl.planning import (
    FarmPlan,
    choose_phase,
    deterministic_plan,
    heuristic_warmup_plan,
    sample_plan_train,
)
from kaggriculture_rl.training import select_worker_actions, spatial_forward
from kaggriculture_rl.types import KaggleAction, Observation, PolicySnapshot


class FrozenHierarchyAgent:
    """Frozen neural policy used for champion self-play, evaluation, and deployment.

    Neural weights remain fixed (`eval()` mode, `requires_grad=False`) while
    `ArenaAdapter` can optionally continue adapting to the live opponent within a match.
    """

    def __init__(
        self,
        snapshot: PolicySnapshot,
        planner_state_dim: int | None = None,
        grand_state_dim: int | None = None,
        context_dim: int | None = None,
        adaptive: bool = True,
        stochastic_policy: bool = True,
        worker_epsilon: float = 0.05,
        device: torch.device | str | None = None,
        expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
    ) -> None:
        inferred = infer_snapshot_dimensions(snapshot)
        resolved_planner_dim = (
            planner_state_dim if planner_state_dim is not None else inferred.planner_state_dim
        )
        resolved_grand_dim = (
            grand_state_dim if grand_state_dim is not None else inferred.grand_state_dim
        )
        resolved_context_dim = context_dim if context_dim is not None else inferred.context_dim

        self.device: torch.device = get_default_device(device)
        self.expansion: ExpansionConfig = expansion

        self.spatial_net = SpatialFarmCNN(
            in_channels=inferred.spatial_channels,
            embedding_dim=inferred.spatial_embed_dim,
        ).to(self.device)
        self.planners = PlannerExperts(
            resolved_planner_dim,
            hidden=inferred.planner_hidden_dim,
        ).to(self.device)
        self.grand_planner = GrandPlanner(
            resolved_grand_dim,
            hidden=inferred.grand_hidden_dim,
        ).to(self.device)
        self.worker = WorkerTransformer(
            inferred.tile_dim,
            resolved_context_dim,
            d_model=inferred.worker_d_model,
        ).to(self.device)

        self.spatial_net.load_state_dict(snapshot["spatial_net"])
        self.planners.load_state_dict(snapshot["planners"])
        self.grand_planner.load_state_dict(snapshot["grand_planner"])
        self.worker.load_state_dict(snapshot["worker"])

        for module in (self.spatial_net, self.planners, self.grand_planner, self.worker):
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)

        self.adaptive: bool = bool(adaptive)
        self.stochastic_policy: bool = bool(stochastic_policy)
        self.worker_epsilon: float = float(worker_epsilon)

        self.previous_day: int = -1
        self.last_clock: int | None = None
        self.phase: int = 0
        self.plan: FarmPlan | None = None
        self.planner_hidden: list[torch.Tensor] = []
        self.adapter: ArenaAdapter = ArenaAdapter()
        self.reset()

    def reset(self) -> None:
        """Reset episode-local hidden states, daily plan, clock, and opponent adapter."""
        self.previous_day = -1
        self.last_clock = None
        self.phase = 0
        self.plan = None
        self.planner_hidden = [
            self.planners.get(i).initial_hidden(device=self.device) for i in range(NUM_PHASES)
        ]
        self.adapter = ArenaAdapter()

    def __call__(
        self,
        obs: Observation,
        configuration: Mapping[str, Any] | None = None,
    ) -> KaggleAction:
        """Compute the next Kaggriculture action dictionary for `obs`."""
        del configuration
        current_clock = int(obs["day"]) * TURNS_PER_DAY + int(obs["hour"])
        if self.last_clock is not None and current_clock < self.last_clock:
            self.reset()
        self.last_clock = current_clock

        if self.adaptive:
            self.adapter.update(obs)

        if int(obs["day"]) != self.previous_day:
            self.previous_day = int(obs["day"])
            value_maps = build_long_term_value_maps(obs)
            if self.adaptive:
                value_maps = self.adapter.adjust_value_maps(value_maps)

            spatial_embedding, plant_logits = spatial_forward(
                self.spatial_net, obs, device=self.device
            )

            with torch.no_grad():
                self.phase, _, _ = choose_phase(
                    self.grand_planner,
                    obs,
                    value_maps,
                    deterministic=not self.stochastic_policy,
                    device=self.device,
                )

            planner = self.planners.get(self.phase)
            hidden = self.planner_hidden[self.phase]
            state_np = encode_planner_state(obs, spatial_embedding, value_maps)
            state = torch.tensor(state_np, dtype=torch.float32, device=self.device)[None]

            with torch.no_grad():
                out = planner(state, hidden)

            self.planner_hidden[self.phase] = out["hidden"].detach()

            if self.stochastic_policy:
                self.plan, _, _, _ = sample_plan_train(
                    out,
                    obs,
                    plant_logits,
                    value_maps,
                    cnn_weight=0.85,
                    expansion=self.expansion,
                )
            else:
                self.plan = deterministic_plan(
                    out,
                    obs,
                    plant_logits,
                    value_maps,
                    cnn_weight=0.85,
                    expansion=self.expansion,
                )

        if self.plan is None:
            value_maps = build_long_term_value_maps(obs)
            _, plant_logits = spatial_forward(self.spatial_net, obs, device=self.device)
            self.plan = heuristic_warmup_plan(
                obs, plant_logits, value_maps, expansion=self.expansion
            )

        hidden_np = self.planner_hidden[self.phase].detach().cpu().numpy()[0]
        tiles, contexts = make_worker_batch(obs, self.plan, hidden_np)
        actions = select_worker_actions(
            self.worker,
            obs,
            tiles,
            contexts,
            epsilon=self.worker_epsilon,
            device=self.device,
        )
        return make_kaggle_action(obs, self.plan, actions, expansion=self.expansion)


def make_submission_agent(
    weights_path: str | Path,
    *,
    adaptive: bool = True,
    stochastic_policy: bool = True,
    worker_epsilon: float = 0.05,
    device: torch.device | str | None = None,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
) -> FrozenHierarchyAgent:
    """Load a snapshot from `weights_path` and return a ready-to-call Kaggle agent."""
    snapshot = load_policy_snapshot(weights_path)
    return FrozenHierarchyAgent(
        snapshot=snapshot,
        adaptive=adaptive,
        stochastic_policy=stochastic_policy,
        worker_epsilon=worker_epsilon,
        device=device,
        expansion=expansion,
    )
