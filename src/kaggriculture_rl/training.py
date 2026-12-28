"""Optimization updates, replay buffer, exploration schedule, and self-play trainer."""

from __future__ import annotations

import logging
import random
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from kaggriculture_rl.actions import make_kaggle_action, worker_mask
from kaggriculture_rl.adapter import ArenaAdapter
from kaggriculture_rl.checkpoints import (
    load_policy_snapshot,
    load_training_checkpoint,
    make_policy_snapshot,
    save_policy_snapshot,
    save_training_checkpoint,
)
from kaggriculture_rl.config import (
    CROPS,
    DAYS_PER_GAME,
    INVALID_PLANT_VALUE,
    NUM_PHASES,
    TURNS_PER_GAME,
    WORKER_ACTIONS,
    TrainingConfig,
)
from kaggriculture_rl.economics import (
    build_long_term_value_maps,
    crop_value_features,
    strategic_value,
)
from kaggriculture_rl.encoding import (
    build_worker_context,
    encode_grand_state,
    encode_planner_state,
    encode_spatial_board,
    encode_worker_region,
    make_worker_batch,
)
from kaggriculture_rl.geometry import active_worker_count
from kaggriculture_rl.models import (
    FarmPlanner,
    GrandPlanner,
    ModelDimensions,
    PlannerExperts,
    SpatialFarmCNN,
    WorkerTransformer,
    default_model_dimensions,
    get_default_device,
    model_device,
)
from kaggriculture_rl.planning import (
    FarmPlan,
    choose_phase,
    heuristic_warmup_plan,
    sample_plan_train,
)
from kaggriculture_rl.rewards import terminal_game_reward, worker_reward
from kaggriculture_rl.types import (
    BoolArray,
    FloatArray,
    GrandTrajectoryRecord,
    Observation,
    PlannerTrajectoryRecord,
    PolicySnapshot,
)

logger = logging.getLogger(__name__)

WorkerTransition = tuple[
    FloatArray,  # tiles
    FloatArray,  # context
    int,  # action
    float,  # reward
    FloatArray,  # next_tiles
    FloatArray,  # next_context
    bool,  # done
    BoolArray,  # next_mask
]


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ReplayBuffer:
    """Fixed-capacity ring buffer storing single-worker DQN transitions."""

    def __init__(self, size: int = 150_000) -> None:
        self.data: deque[WorkerTransition] = deque(maxlen=size)

    def add(
        self,
        tiles: FloatArray,
        context: FloatArray,
        action: int,
        reward: float,
        next_tiles: FloatArray,
        next_context: FloatArray,
        done: bool,
        next_mask: BoolArray,
    ) -> None:
        """Append one worker transition tuple."""
        self.data.append(
            (tiles, context, action, reward, next_tiles, next_context, done, next_mask)
        )

    def sample(self, batch_size: int) -> list[WorkerTransition]:
        """Uniformly sample `batch_size` transitions without replacement."""
        return random.sample(self.data, batch_size)

    def __len__(self) -> int:
        return len(self.data)


def spatial_forward(
    spatial_net: SpatialFarmCNN,
    obs: Observation,
    device: torch.device | str | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Run `spatial_net` in no-grad mode and return `(embedding[128], plant_logits[5,10,10])`."""
    target_device = model_device(spatial_net, device)
    board = torch.tensor(
        encode_spatial_board(obs),
        dtype=torch.float32,
        device=target_device,
    )[None]
    with torch.no_grad():
        embedding, logits = spatial_net(board)
    return (
        embedding[0].detach().cpu().numpy().astype(np.float32, copy=False),
        logits[0].detach().cpu().numpy().astype(np.float32, copy=False),
    )


def train_spatial_model(
    spatial_net: SpatialFarmCNN,
    optimizer: optim.Optimizer,
    obs: Observation,
    value_maps: FloatArray,
    temperature: float = 30.0,
    device: torch.device | str | None = None,
) -> float | None:
    """Update `spatial_net` using soft cross-entropy against economic planting value maps."""
    target_device = model_device(spatial_net, device)
    board = torch.tensor(
        encode_spatial_board(obs),
        dtype=torch.float32,
        device=target_device,
    )[None]
    _, logits = spatial_net(board)

    value_tensor = torch.tensor(value_maps, dtype=torch.float32, device=target_device)
    losses: list[torch.Tensor] = []
    threshold = INVALID_PLANT_VALUE / 2.0

    for crop_i in range(len(CROPS)):
        values = value_tensor[crop_i].reshape(-1)
        pred = logits[0, crop_i].reshape(-1)
        valid = values > threshold
        if int(valid.sum().item()) < 2:
            continue

        target_distribution = torch.softmax(values[valid] / temperature, dim=0)
        predicted_log_probs = torch.log_softmax(pred[valid], dim=0)
        losses.append(-(target_distribution * predicted_log_probs).sum())

    if not losses:
        return None

    loss = torch.stack(losses).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(spatial_net.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def select_worker_actions(
    net: WorkerTransformer,
    obs: Observation,
    tiles: FloatArray,
    contexts: FloatArray,
    epsilon: float,
    device: torch.device | str | None = None,
) -> list[int]:
    """Select epsilon-greedy legal actions for each worker row in `tiles`/`contexts`."""
    target_device = model_device(net, device)
    tile_tensor = torch.tensor(tiles, dtype=torch.float32, device=target_device)
    context_tensor = torch.tensor(contexts, dtype=torch.float32, device=target_device)

    with torch.no_grad():
        q_values = net(tile_tensor, context_tensor)

    actions: list[int] = []
    for worker_idx in range(len(tiles)):
        mask = worker_mask(obs, worker_idx)
        legal = np.where(mask)[0]

        if random.random() < epsilon:
            action = int(np.random.choice(legal))
        else:
            values = q_values[worker_idx].clone()
            invalid = torch.tensor(~mask, dtype=torch.bool, device=target_device)
            values[invalid] = -1e9
            action = int(values.argmax().item())

        actions.append(action)

    return actions


def train_worker(
    policy: WorkerTransformer,
    target: WorkerTransformer,
    optimizer: optim.Optimizer,
    replay: ReplayBuffer,
    batch_size: int = 128,
    gamma: float = 0.99,
    device: torch.device | str | None = None,
) -> float | None:
    """Perform one masked DQN smooth-L1 update step on `policy`."""
    if len(replay) < batch_size:
        return None

    target_device = model_device(policy, device)
    batch = replay.sample(batch_size)
    s_t, s_c, actions, rewards, n_t, n_c, dones, next_masks = zip(*batch, strict=True)

    s_t_tensor = torch.tensor(np.stack(s_t), dtype=torch.float32, device=target_device)
    s_c_tensor = torch.tensor(np.stack(s_c), dtype=torch.float32, device=target_device)
    n_t_tensor = torch.tensor(np.stack(n_t), dtype=torch.float32, device=target_device)
    n_c_tensor = torch.tensor(np.stack(n_c), dtype=torch.float32, device=target_device)
    a_tensor = torch.tensor(actions, dtype=torch.long, device=target_device)
    r_tensor = torch.tensor(rewards, dtype=torch.float32, device=target_device)
    d_tensor = torch.tensor(dones, dtype=torch.float32, device=target_device)
    nm_tensor = torch.tensor(np.stack(next_masks), dtype=torch.bool, device=target_device)

    q = policy(s_t_tensor, s_c_tensor).gather(1, a_tensor[:, None]).squeeze(1)

    with torch.no_grad():
        next_q = target(n_t_tensor, n_c_tensor)
        next_q[~nm_tensor] = -1e9
        target_q = r_tensor + gamma * (1.0 - d_tensor) * next_q.max(dim=1).values

    loss = F.smooth_l1_loss(q, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    optimizer.step()
    return float(loss.item())


def train_planner(
    planner: FarmPlanner,
    optimizer: optim.Optimizer,
    trajectory: Sequence[PlannerTrajectoryRecord],
    gamma: float = 0.995,
    clip: float = 0.20,
    epochs: int = 4,
    teacher_weight: float = 0.10,
    device: torch.device | str | None = None,
) -> float | None:
    """Run numerically-guarded clipped PPO + capital-teacher update for one phase planner."""
    if len(trajectory) < 2:
        return None

    target_device = model_device(planner, device)

    returns_list: list[float] = []
    running_return = 0.0
    for record in reversed(trajectory):
        reward = float(record["reward"])
        if not np.isfinite(reward):
            reward = 0.0
        running_return = reward + gamma * running_return
        returns_list.append(running_return)
    returns_list.reverse()

    states_np = np.nan_to_num(
        np.stack([record["state"] for record in trajectory]).astype(np.float32),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    hidden_np = np.nan_to_num(
        np.stack([record["hidden"] for record in trajectory]).astype(np.float32),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )

    states = torch.tensor(states_np, dtype=torch.float32, device=target_device)
    hidden = torch.tensor(hidden_np, dtype=torch.float32, device=target_device)
    old_logp = torch.nan_to_num(
        torch.tensor(
            [record["logp"] for record in trajectory], dtype=torch.float32, device=target_device
        ),
        nan=0.0,
        posinf=20.0,
        neginf=-20.0,
    )
    old_values = torch.nan_to_num(
        torch.tensor(
            [record["value"] for record in trajectory], dtype=torch.float32, device=target_device
        ),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    returns = torch.clamp(
        torch.nan_to_num(
            torch.tensor(returns_list, dtype=torch.float32, device=target_device),
            nan=0.0,
            posinf=1e6,
            neginf=-1e6,
        ),
        -10000.0,
        10000.0,
    )

    hire = torch.tensor(
        [record["action"]["hire"] for record in trajectory], dtype=torch.long, device=target_device
    )
    land = torch.tensor(
        [record["action"]["land"] for record in trajectory], dtype=torch.long, device=target_device
    )
    regions = torch.tensor(
        [record["action"]["regions"] for record in trajectory],
        dtype=torch.long,
        device=target_device,
    )
    roles = torch.tensor(
        [record["action"]["roles"] for record in trajectory], dtype=torch.long, device=target_device
    )
    crops = torch.tensor(
        [record["action"]["crops"] for record in trajectory], dtype=torch.long, device=target_device
    )
    legal_regions = torch.tensor(
        [record["action"]["legal_regions"] for record in trajectory],
        dtype=torch.bool,
        device=target_device,
    )
    ppo_hire_active = torch.tensor(
        [bool(record["action"].get("ppo_hire_active", True)) for record in trajectory],
        dtype=torch.float32,
        device=target_device,
    )
    ppo_land_active = torch.tensor(
        [bool(record["action"].get("ppo_land_active", True)) for record in trajectory],
        dtype=torch.float32,
        device=target_device,
    )

    advantage = torch.nan_to_num(returns - old_values, nan=0.0, posinf=0.0, neginf=0.0)
    advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)

    last_loss: float | None = None

    for _ in range(epochs):
        out = planner(states, hidden)

        for name in ("hire", "land", "regions", "roles", "crops", "value"):
            if not torch.isfinite(out[name]).all():
                optimizer.zero_grad(set_to_none=True)
                logger.warning("Skipped planner PPO update because %s contained NaN/Inf.", name)
                return None

        region_logits = out["regions"].masked_fill(~legal_regions[:, None, :], -1e9)

        d_hire = Categorical(logits=out["hire"])
        d_land = Categorical(logits=out["land"])
        d_region = Categorical(logits=region_logits)
        d_role = Categorical(logits=out["roles"])
        d_crop = Categorical(logits=out["crops"])

        new_logp = (
            d_hire.log_prob(hire) * ppo_hire_active
            + d_land.log_prob(land) * ppo_land_active
            + d_region.log_prob(regions).sum(dim=1)
            + d_role.log_prob(roles).sum(dim=1)
            + d_crop.log_prob(crops).sum(dim=1)
        )

        entropy = (
            d_hire.entropy() * ppo_hire_active
            + d_land.entropy() * ppo_land_active
            + d_region.entropy().sum(dim=1)
            + d_role.entropy().sum(dim=1)
            + d_crop.entropy().sum(dim=1)
        ).mean()

        log_ratio = torch.clamp(new_logp - old_logp, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)

        policy_loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()
        value_loss = F.smooth_l1_loss(out["value"].squeeze(1), returns)

        teacher_terms: list[torch.Tensor] = []
        forced_hire_mask = ppo_hire_active < 0.5
        forced_land_mask = ppo_land_active < 0.5

        if forced_hire_mask.any():
            teacher_terms.append(
                F.cross_entropy(out["hire"][forced_hire_mask], hire[forced_hire_mask])
            )
        if forced_land_mask.any():
            teacher_terms.append(
                F.cross_entropy(out["land"][forced_land_mask], land[forced_land_mask])
            )

        capital_teacher_loss = (
            torch.stack(teacher_terms).mean()
            if teacher_terms
            else torch.zeros((), device=target_device)
        )

        loss = (
            policy_loss + 0.5 * value_loss - 0.01 * entropy + teacher_weight * capital_teacher_loss
        )

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            logger.warning("Skipped non-finite planner PPO loss before optimizer.step().")
            return None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(planner.parameters(), 5.0)
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            optimizer.zero_grad(set_to_none=True)
            logger.warning("Skipped planner optimizer step because gradient norm was NaN/Inf.")
            return None

        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


def train_grand_planner(
    grand_planner: GrandPlanner,
    optimizer: optim.Optimizer,
    trajectory: Sequence[GrandTrajectoryRecord],
    gamma: float = 0.99,
    clip: float = 0.20,
    epochs: int = 4,
    device: torch.device | str | None = None,
) -> float | None:
    """Run clipped PPO update on `grand_planner` over multi-day episode segments."""
    if len(trajectory) < 2:
        return None

    target_device = model_device(grand_planner, device)

    states_np = np.nan_to_num(
        np.stack([record["state"] for record in trajectory]).astype(np.float32),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    grand_states = torch.tensor(states_np, dtype=torch.float32, device=target_device)
    grand_actions = torch.tensor(
        [record["phase"] for record in trajectory],
        dtype=torch.long,
        device=target_device,
    )
    grand_old_logp = torch.nan_to_num(
        torch.tensor(
            [record["logp"] for record in trajectory], dtype=torch.float32, device=target_device
        ),
        nan=0.0,
        posinf=20.0,
        neginf=-20.0,
    )

    returns: list[float] = []
    running_return = 0.0
    for record in reversed(trajectory):
        reward = float(record["reward"])
        if not np.isfinite(reward):
            reward = 0.0
        running_return = reward + gamma * running_return
        returns.append(running_return)
    returns.reverse()
    grand_returns = torch.tensor(returns, dtype=torch.float32, device=target_device)

    last_loss: float | None = None
    for _ in range(epochs):
        out = grand_planner(grand_states)
        if not (torch.isfinite(out["phase_logits"]).all() and torch.isfinite(out["value"]).all()):
            optimizer.zero_grad(set_to_none=True)
            logger.warning("Skipped grand planner PPO update due to non-finite outputs.")
            return None

        dist = Categorical(logits=out["phase_logits"])
        new_logp = dist.log_prob(grand_actions)
        values = out["value"].squeeze(1)

        advantage = grand_returns - values.detach()
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)

        log_ratio = torch.clamp(new_logp - grand_old_logp, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        clipped_ratio = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)

        policy_loss = -torch.min(ratio * advantage, clipped_ratio * advantage).mean()
        value_loss = F.mse_loss(values, grand_returns)
        entropy = dist.entropy().mean()
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

        if not torch.isfinite(loss):
            optimizer.zero_grad(set_to_none=True)
            logger.warning("Skipped non-finite grand planner loss.")
            return None

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(grand_planner.parameters(), 10.0)
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            optimizer.zero_grad(set_to_none=True)
            logger.warning("Skipped grand planner optimizer step due to non-finite grad norm.")
            return None
        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


def compute_epsilon(
    game: int,
    step: int,
    global_step: int,
    config: TrainingConfig,
) -> tuple[float, str, int]:
    """Compute worker epsilon, exploration mode label, and zero-based cycle game index."""
    if game < config.eps_reheat_interval_games:
        epsilon = config.eps_end + (config.eps_start - config.eps_end) * float(
            np.exp(-global_step / config.eps_decay_steps)
        )
        return (float(epsilon), "INITIAL DECAY", game)

    exploration_cycle = game // config.eps_reheat_interval_games
    exploration_cycle_game = game % config.eps_reheat_interval_games
    steps_since_reheat = exploration_cycle_game * TURNS_PER_GAME + step
    epsilon = config.eps_end + (config.eps_reheat - config.eps_end) * float(
        np.exp(-steps_since_reheat / config.eps_reheat_decay_steps)
    )
    return (float(epsilon), f"REHEAT #{exploration_cycle}", exploration_cycle_game)


@dataclass
class GameSummary:
    """Per-episode telemetry returned by `HierarchicalTrainer.train_game()`."""

    game: int
    stage: str
    opponent_name: str
    my_score: float
    opponent_score: float
    margin: float
    game_reward: float
    max_money: float
    max_strategic_value: float
    epsilon: float
    exploration_mode: str
    cnn_weight: float
    replay_size: int
    spatial_loss: float
    worker_loss: float
    planner_loss: float
    grand_loss: float
    action_counts: Counter[str]
    market_counts: Counter[str]


class HierarchicalTrainer:
    """Manages the three-stage curriculum, checkpointing, and champion self-play loop."""

    def __init__(
        self,
        config: TrainingConfig,
        env_factory: Any | None = None,
    ) -> None:
        self.config = config
        self.env_factory = env_factory
        self.device: torch.device = get_default_device(config.device)

        if config.seed is not None:
            seed_everything(config.seed)

        config.ensure_dirs()

        self.dims: ModelDimensions = default_model_dimensions(
            planner_hidden_dim=config.planner_hidden_dim,
            grand_hidden_dim=config.grand_hidden_dim,
            worker_d_model=config.worker_d_model,
        )

        self.spatial_net = SpatialFarmCNN(
            in_channels=self.dims.spatial_channels,
            embedding_dim=self.dims.spatial_embed_dim,
        ).to(self.device)
        self.grand_planner = GrandPlanner(
            self.dims.grand_state_dim,
            hidden=self.dims.grand_hidden_dim,
        ).to(self.device)
        self.planners = PlannerExperts(
            self.dims.planner_state_dim,
            hidden=self.dims.planner_hidden_dim,
        ).to(self.device)
        self.worker = WorkerTransformer(
            tile_dim=self.dims.tile_dim,
            context_dim=self.dims.context_dim,
            d_model=self.dims.worker_d_model,
        ).to(self.device)
        self.target_worker = WorkerTransformer(
            tile_dim=self.dims.tile_dim,
            context_dim=self.dims.context_dim,
            d_model=self.dims.worker_d_model,
        ).to(self.device)
        self.target_worker.load_state_dict(self.worker.state_dict())

        self.spatial_opt = optim.Adam(self.spatial_net.parameters(), lr=config.spatial_lr)
        self.worker_opt = optim.Adam(self.worker.parameters(), lr=config.worker_lr)
        self.planner_opt = optim.Adam(self.planners.parameters(), lr=config.planner_lr)
        self.grand_opt = optim.Adam(self.grand_planner.parameters(), lr=config.grand_lr)

        self.replay = ReplayBuffer(size=config.replay_capacity)
        self.start_game: int = 0
        self.global_step: int = 0
        self.score_history: list[float] = []
        self.champion_snapshot: PolicySnapshot | None = None
        self.champion_game: int | None = None

        self._restore_if_available()

    def _restore_if_available(self) -> None:
        cfg = self.config
        if cfg.resume_training and cfg.latest_checkpoint_path.exists():
            try:
                checkpoint = load_training_checkpoint(
                    cfg.latest_checkpoint_path,
                    self.spatial_net,
                    self.planners,
                    self.grand_planner,
                    self.worker,
                    self.target_worker,
                    self.spatial_opt,
                    self.planner_opt,
                    self.grand_opt,
                    self.worker_opt,
                    device=self.device,
                )
                self.start_game = int(checkpoint.get("game", -1)) + 1
                self.global_step = int(checkpoint.get("global_step", 0))
                self.score_history = list(checkpoint.get("score_history", []))
                self.champion_game = checkpoint.get("champion_game", None)
                logger.info(
                    "Restored training checkpoint: starting at game %d (global_step=%d).",
                    self.start_game + 1,
                    self.global_step,
                )
            except Exception as exc:
                logger.warning("Checkpoint incompatible (%s); starting with fresh weights.", exc)
                self.start_game = 0
                self.global_step = 0
                self.score_history = []

        if cfg.champion_latest_path.exists():
            try:
                self.champion_snapshot = load_policy_snapshot(cfg.champion_latest_path)
                self.champion_game = self.champion_snapshot.get("game", self.champion_game)
                logger.info("Loaded existing champion from game %s.", self.champion_game)
            except Exception as exc:
                logger.warning("Existing champion incompatible (%s); ignoring.", exc)
                self.champion_snapshot = None
                self.champion_game = None

    def _make_training_env(self) -> tuple[Any, Any, str]:
        from kaggriculture_rl.agent import FrozenHierarchyAgent
        from kaggriculture_rl.evaluation import make_kaggriculture_env

        create_env = self.env_factory or make_kaggriculture_env
        cfg = self.config
        env = create_env(
            {"episodeSteps": TURNS_PER_GAME},
            cfg.selfplay_debug if self.champion_snapshot is not None else False,
        )

        if self.champion_snapshot is None:
            opponent: Any = "starter"
            opponent_name = "starter"
        else:
            opponent = FrozenHierarchyAgent(
                snapshot=self.champion_snapshot,
                planner_state_dim=self.dims.planner_state_dim,
                grand_state_dim=self.dims.grand_state_dim,
                context_dim=self.dims.context_dim,
                adaptive=True,
                stochastic_policy=cfg.frozen_stochastic_policy,
                worker_epsilon=cfg.frozen_worker_epsilon,
                device=self.device,
                expansion=cfg.expansion,
            )
            opponent_name = f"Champion {self.champion_snapshot.get('game', '?')}"

        trainer = env.train([None, opponent])
        return env, trainer, opponent_name

    def _validate_loaded_champion(self) -> None:
        from kaggriculture_rl.evaluation import validate_snapshot_vs_starter

        if self.champion_snapshot is None:
            return

        cfg = self.config
        logger.info("Validating loaded champion %s before self-play...", self.champion_game)
        health = validate_snapshot_vs_starter(
            self.champion_snapshot,
            self.dims.planner_state_dim,
            self.dims.grand_state_dim,
            self.dims.context_dim,
            num_games=cfg.champion_health_games,
            min_score=cfg.promotion_min_score,
            stochastic_policy=cfg.frozen_stochastic_policy,
            worker_epsilon=cfg.frozen_worker_epsilon,
            debug=cfg.selfplay_debug,
            device=self.device,
            expansion=cfg.expansion,
            env_factory=self.env_factory,
        )
        if not health["healthy"]:
            logger.warning(
                "Saved champion failed health check (mean_score=$%.0f, errors=%d); "
                "falling back to starter opponent.",
                health["mean_score"],
                health["error_matches"],
            )
            self.champion_snapshot = None
            self.champion_game = None

    def _run_selfplay_gate(self, game: int) -> None:
        from kaggriculture_rl.evaluation import evaluate_challenger, validate_snapshot_vs_starter

        cfg = self.config
        checkpoint_game = game + 1
        challenger_snapshot = make_policy_snapshot(
            self.spatial_net,
            self.planners,
            self.grand_planner,
            self.worker,
            game=checkpoint_game,
            global_step=self.global_step,
        )
        save_policy_snapshot(cfg.challenger_temp_path, challenger_snapshot)

        if self.champion_snapshot is None:
            health = validate_snapshot_vs_starter(
                challenger_snapshot,
                self.dims.planner_state_dim,
                self.dims.grand_state_dim,
                self.dims.context_dim,
                num_games=cfg.champion_health_games,
                min_score=cfg.promotion_min_score,
                stochastic_policy=cfg.frozen_stochastic_policy,
                worker_epsilon=cfg.frozen_worker_epsilon,
                debug=cfg.selfplay_debug,
                device=self.device,
                expansion=cfg.expansion,
                env_factory=self.env_factory,
            )
            if health["healthy"]:
                self.champion_snapshot = challenger_snapshot
                self.champion_game = checkpoint_game
                save_policy_snapshot(cfg.champion_latest_path, self.champion_snapshot)
                logger.info(
                    "Initial champion created at game %d (mean_score=$%.0f).",
                    self.champion_game,
                    health["mean_score"],
                )
            else:
                logger.info(
                    "Initial champion rejected at game %d (mean_score=$%.0f, errors=%d).",
                    checkpoint_game,
                    health["mean_score"],
                    health["error_matches"],
                )
        else:
            result = evaluate_challenger(
                challenger_snapshot,
                self.champion_snapshot,
                self.dims.planner_state_dim,
                self.dims.grand_state_dim,
                self.dims.context_dim,
                num_games=cfg.selfplay_eval_games,
                stochastic_policy=cfg.frozen_stochastic_policy,
                worker_epsilon=cfg.frozen_worker_epsilon,
                debug=cfg.selfplay_debug,
                device=self.device,
                expansion=cfg.expansion,
                env_factory=self.env_factory,
            )
            promoted = (
                result["win_rate"] >= cfg.promotion_win_rate
                and result["mean_margin"] > 0.0
                and result["mean_challenger_score"] >= cfg.promotion_min_score
                and result["error_matches"] == 0
            )
            if promoted:
                old_game = self.champion_game
                self.champion_snapshot = challenger_snapshot
                self.champion_game = checkpoint_game
                save_policy_snapshot(cfg.champion_latest_path, self.champion_snapshot)
                logger.info(
                    "PROMOTED challenger %d over champion %s (win_rate=%.1f%%, margin=%+.0f).",
                    checkpoint_game,
                    old_game,
                    result["win_rate"] * 100.0,
                    result["mean_margin"],
                )
            else:
                logger.info(
                    "REJECTED challenger %d vs champion %s (win_rate=%.1f%%, margin=%+.0f).",
                    checkpoint_game,
                    self.champion_game,
                    result["win_rate"] * 100.0,
                    result["mean_margin"],
                )

        if cfg.challenger_temp_path.exists():
            cfg.challenger_temp_path.unlink()

    def train(self) -> list[GameSummary]:
        """Run the full training loop from `start_game` up to `config.num_games`."""
        from kaggriculture_rl.evaluation import is_bad_agent_status

        cfg = self.config
        self._validate_loaded_champion()
        env, env_trainer, opponent_name = self._make_training_env()
        logger.info("Training opponent: %s", opponent_name)

        summaries: list[GameSummary] = []

        for game in range(self.start_game, cfg.num_games):
            if game > 0 and game % cfg.eps_reheat_interval_games == 0:
                logger.info(
                    "Exploration reheat at game %d: epsilon -> %.2f",
                    game + 1,
                    cfg.eps_reheat,
                )

            worker_warmup = game < cfg.worker_warmup_games
            train_planner_now = game >= cfg.worker_warmup_games
            train_grand_now = game >= cfg.grand_start_game

            if worker_warmup:
                stage = "SPATIAL + WORKER WARMUP"
            elif not train_grand_now:
                stage = "PLANNER TRAINING"
            else:
                stage = "FULL HIERARCHY"

            if game == cfg.grand_start_game:
                base_state = self.planners.get(0).state_dict()
                for phase_i in range(1, NUM_PHASES):
                    self.planners.get(phase_i).load_state_dict(base_state)
                logger.info("Copied Planner 0 weights into experts 1..%d.", NUM_PHASES - 1)

            obs: Observation = env_trainer.reset()
            arena_adapter = ArenaAdapter()
            planner_hidden = [
                self.planners.get(i).initial_hidden(device=self.device) for i in range(NUM_PHASES)
            ]

            previous_day = -1
            previous_shops: tuple[str, ...] | None = None
            phase = 0
            plan: FarmPlan | None = None
            current_record: PlannerTrajectoryRecord | None = None
            current_grand_record: GrandTrajectoryRecord | None = None
            planner_trajs: dict[int, list[PlannerTrajectoryRecord]] = {
                i: [] for i in range(NUM_PHASES)
            }
            grand_traj: list[GrandTrajectoryRecord] = []

            worker_losses: list[float] = []
            planner_losses: list[float] = []
            spatial_losses: list[float] = []
            grand_loss_value = float("nan")

            action_counts: Counter[str] = Counter()
            market_counts: Counter[str] = Counter()
            max_money = 0.0
            max_strategic_val = strategic_value(obs)

            done = False
            step = 0
            epsilon = cfg.eps_start
            exploration_mode = "INITIAL DECAY"
            cnn_weight = 0.0

            while not done and step < TURNS_PER_GAME:
                arena_adapter.update(obs)

                if int(obs["day"]) != previous_day:
                    if current_record is not None:
                        current_record["reward"] = (
                            strategic_value(obs) - current_record["start_value"]
                        ) / 100.0
                        planner_trajs[current_record["phase"]].append(current_record)
                        current_record = None

                    previous_day = int(obs["day"])
                    base_value_maps = build_long_term_value_maps(obs)
                    value_maps = arena_adapter.adjust_value_maps(base_value_maps)

                    spatial_loss = train_spatial_model(
                        self.spatial_net,
                        self.spatial_opt,
                        obs,
                        value_maps,
                        temperature=cfg.spatial_temperature,
                        device=self.device,
                    )
                    if spatial_loss is not None:
                        spatial_losses.append(spatial_loss)

                    spatial_embedding, plant_logits = spatial_forward(
                        self.spatial_net, obs, device=self.device
                    )
                    cnn_weight = min(
                        cfg.cnn_max_weight,
                        cfg.cnn_max_weight * (self.global_step / max(1, cfg.cnn_blend_steps)),
                    )

                    current_shops = tuple(obs.get("town", {}).get("unlocked_shops", []))
                    shops_changed = previous_shops is not None and current_shops != previous_shops
                    phase_checkpoint = int(obs["day"]) % cfg.phase_decision_interval == 0
                    replan_phase = shops_changed or phase_checkpoint

                    if not train_grand_now:
                        phase = 0
                    elif replan_phase:
                        if current_grand_record is not None:
                            current_grand_record["reward"] = (
                                strategic_value(obs) - current_grand_record["start_value"]
                            ) / 100.0
                            grand_traj.append(current_grand_record)

                        grand_state_np = encode_grand_state(obs, value_maps)
                        with torch.no_grad():
                            phase, phase_logp, phase_value = choose_phase(
                                self.grand_planner, obs, value_maps, device=self.device
                            )
                        current_grand_record = {
                            "state": grand_state_np,
                            "phase": phase,
                            "logp": float(phase_logp.item()),
                            "value": float(phase_value.item()),
                            "start_value": strategic_value(obs),
                        }

                    previous_shops = current_shops

                    crop_vals = crop_value_features(value_maps)
                    best_crop_i = int(np.argmax(crop_vals[::2]))
                    logger.debug(
                        "Game %d | Day %d/%d | Turn %d/%d | Phase %d | Best %s | CNN %.2f",
                        game + 1,
                        int(obs["day"]),
                        DAYS_PER_GAME - 1,
                        step,
                        TURNS_PER_GAME,
                        phase,
                        CROPS[best_crop_i],
                        cnn_weight,
                    )

                    if worker_warmup:
                        plan = heuristic_warmup_plan(
                            obs, plant_logits, value_maps, expansion=cfg.expansion
                        )
                    else:
                        planner = self.planners.get(phase)
                        hidden = planner_hidden[phase]
                        hidden_in = hidden.detach().cpu().numpy()[0]
                        state_np = encode_planner_state(obs, spatial_embedding, value_maps)
                        state = torch.tensor(state_np, dtype=torch.float32, device=self.device)[
                            None
                        ]
                        with torch.no_grad():
                            out = planner(state, hidden)
                        planner_hidden[phase] = out["hidden"].detach()

                        plan, planner_action, planner_logp, planner_value = sample_plan_train(
                            out,
                            obs,
                            plant_logits,
                            value_maps,
                            cnn_weight,
                            expansion=cfg.expansion,
                        )
                        current_record = {
                            "phase": phase,
                            "state": state_np,
                            "hidden": hidden_in,
                            "action": planner_action,
                            "logp": planner_logp,
                            "value": planner_value,
                            "start_value": strategic_value(obs),
                        }

                assert plan is not None
                active_phase = 0 if worker_warmup else phase
                hidden_np = planner_hidden[active_phase].detach().cpu().numpy()[0]
                tiles, contexts = make_worker_batch(obs, plan, hidden_np)

                epsilon, exploration_mode, _ = compute_epsilon(game, step, self.global_step, cfg)
                worker_actions = select_worker_actions(
                    self.worker, obs, tiles, contexts, epsilon, device=self.device
                )

                for action_i in worker_actions:
                    op, arg = WORKER_ACTIONS[action_i]
                    action_counts[op if arg is None else f"{op}_{arg}"] += 1

                action = make_kaggle_action(obs, plan, worker_actions, expansion=cfg.expansion)
                for market_order in action["market"]:
                    if market_order:
                        market_counts[str(market_order[0])] += 1

                old_day = int(obs["day"])
                next_obs, _, done, _ = env_trainer.step(action)
                option_finished = bool(done or int(next_obs["day"]) != old_day)

                p_next = int(next_obs["player"])
                next_workers = active_worker_count(next_obs["farms"][p_next])

                for worker_idx, worker_action in enumerate(worker_actions):
                    reward_i = worker_reward(obs, next_obs, plan, worker_idx, worker_action)
                    if not option_finished and worker_idx < next_workers:
                        next_tiles = encode_worker_region(next_obs, plan, worker_idx)
                        next_context = build_worker_context(next_obs, plan, worker_idx, hidden_np)
                        next_mask = worker_mask(next_obs, worker_idx)
                    else:
                        next_tiles = np.zeros_like(tiles[worker_idx])
                        next_context = np.zeros_like(contexts[worker_idx])
                        next_mask = np.zeros(len(WORKER_ACTIONS), dtype=bool)
                        next_mask[0] = True

                    self.replay.add(
                        tiles[worker_idx],
                        contexts[worker_idx],
                        worker_action,
                        reward_i,
                        next_tiles,
                        next_context,
                        option_finished,
                        next_mask,
                    )

                obs = next_obs
                step += 1
                self.global_step += 1

                p_now = int(obs["player"])
                max_money = max(max_money, float(obs["farms"][p_now]["money"]))
                max_strategic_val = max(max_strategic_val, strategic_value(obs))

                if (
                    len(self.replay) >= cfg.replay_warmup
                    and self.global_step % cfg.worker_train_interval == 0
                ):
                    w_loss = train_worker(
                        self.worker,
                        self.target_worker,
                        self.worker_opt,
                        self.replay,
                        batch_size=cfg.batch_size,
                        gamma=cfg.worker_gamma,
                        device=self.device,
                    )
                    if w_loss is not None:
                        worker_losses.append(w_loss)

                if self.global_step % cfg.target_update_steps == 0:
                    self.target_worker.load_state_dict(self.worker.state_dict())

            if self.champion_snapshot is not None:
                try:
                    opponent_status = env.steps[-1][1].status
                except (IndexError, AttributeError) as exc:
                    raise RuntimeError("Could not inspect opponent status at end of game.") from exc
                if is_bad_agent_status(opponent_status):
                    raise RuntimeError(
                        f"Frozen Champion {self.champion_game} failed during Game {game + 1}: "
                        f"status={opponent_status}"
                    )

            player = int(obs["player"])
            my_score = float(obs["farms"][player]["money"])
            opponent_score = float(obs["farms"][1 - player]["money"])
            margin = my_score - opponent_score
            g_reward = terminal_game_reward(my_score, opponent_score)
            self.score_history.append(margin)

            if current_record is not None:
                current_record["reward"] = (
                    strategic_value(obs) - current_record["start_value"]
                ) / 100.0
                planner_trajs[current_record["phase"]].append(current_record)

            for traj in planner_trajs.values():
                if traj:
                    traj[-1]["reward"] += g_reward

            if current_grand_record is not None:
                current_grand_record["reward"] = (
                    strategic_value(obs) - current_grand_record["start_value"]
                ) / 100.0 + g_reward
                grand_traj.append(current_grand_record)

            if train_planner_now:
                for phase_id, traj in planner_trajs.items():
                    if len(traj) < 2:
                        continue
                    p_loss = train_planner(
                        self.planners.get(phase_id),
                        self.planner_opt,
                        traj,
                        gamma=cfg.planner_gamma,
                        clip=cfg.planner_clip,
                        epochs=cfg.planner_epochs,
                        teacher_weight=cfg.planner_teacher_weight,
                        device=self.device,
                    )
                    if p_loss is not None:
                        planner_losses.append(p_loss)

            if train_grand_now and len(grand_traj) >= 2:
                g_loss = train_grand_planner(
                    self.grand_planner,
                    self.grand_opt,
                    grand_traj,
                    gamma=cfg.grand_gamma,
                    clip=cfg.grand_clip,
                    epochs=cfg.grand_epochs,
                    device=self.device,
                )
                if g_loss is not None:
                    grand_loss_value = g_loss

            summary = GameSummary(
                game=game + 1,
                stage=stage,
                opponent_name=opponent_name,
                my_score=my_score,
                opponent_score=opponent_score,
                margin=margin,
                game_reward=g_reward,
                max_money=max_money,
                max_strategic_value=max_strategic_val,
                epsilon=epsilon,
                exploration_mode=exploration_mode,
                cnn_weight=cnn_weight,
                replay_size=len(self.replay),
                spatial_loss=float(np.mean(spatial_losses)) if spatial_losses else float("nan"),
                worker_loss=float(np.mean(worker_losses)) if worker_losses else float("nan"),
                planner_loss=float(np.mean(planner_losses)) if planner_losses else float("nan"),
                grand_loss=grand_loss_value,
                action_counts=action_counts,
                market_counts=market_counts,
            )
            summaries.append(summary)

            logger.info(
                "Game %d COMPLETE [%s vs %s] | score=$%,.0f vs $%,.0f (margin %+,.0f) | "
                "eps=%.3f | losses(S=%.4f W=%.4f P=%.4f G=%.4f)",
                summary.game,
                summary.stage,
                summary.opponent_name,
                summary.my_score,
                summary.opponent_score,
                summary.margin,
                summary.epsilon,
                summary.spatial_loss,
                summary.worker_loss,
                summary.planner_loss,
                summary.grand_loss,
            )

            if (game + 1) % cfg.selfplay_interval == 0:
                self._run_selfplay_gate(game)
                env, env_trainer, opponent_name = self._make_training_env()
                logger.info("Next training block opponent: %s", opponent_name)

            if (game + 1) % cfg.save_every_games == 0:
                save_training_checkpoint(
                    cfg.latest_checkpoint_path,
                    game=game,
                    global_step=self.global_step,
                    spatial_net=self.spatial_net,
                    planners=self.planners,
                    grand_planner=self.grand_planner,
                    worker=self.worker,
                    target_worker=self.target_worker,
                    spatial_opt=self.spatial_opt,
                    planner_opt=self.planner_opt,
                    grand_opt=self.grand_opt,
                    worker_opt=self.worker_opt,
                    score_history=self.score_history,
                    champion_game=self.champion_game,
                )
                logger.info(
                    "Saved checkpoint to %s at game %d.", cfg.latest_checkpoint_path, game + 1
                )

        return summaries
