"""Unit tests for DQN, spatial CNN, PPO updates, exploration schedule, and Trainer loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.optim as optim

from kaggriculture_rl.config import WORKER_ACTIONS, TrainingConfig
from kaggriculture_rl.economics import build_long_term_value_maps
from kaggriculture_rl.encoding import encode_grand_state, encode_planner_state
from kaggriculture_rl.models import (
    FarmPlanner,
    GrandPlanner,
    ModelDimensions,
    SpatialFarmCNN,
    WorkerTransformer,
)
from kaggriculture_rl.planning import sample_plan_train
from kaggriculture_rl.training import (
    HierarchicalTrainer,
    ReplayBuffer,
    compute_epsilon,
    select_worker_actions,
    spatial_forward,
    train_grand_planner,
    train_planner,
    train_spatial_model,
    train_worker,
)
from kaggriculture_rl.types import GrandTrajectoryRecord, PlannerTrajectoryRecord
from tests.conftest import make_env_factory, make_obs


def test_spatial_forward_and_train_spatial_model() -> None:
    obs = make_obs(day=0)
    value_maps = build_long_term_value_maps(obs)
    net = SpatialFarmCNN()
    opt = optim.Adam(net.parameters(), lr=1e-3)

    emb, logits = spatial_forward(net, obs)
    assert emb.shape == (128,)
    assert logits.shape == (5, 10, 10)

    loss = train_spatial_model(net, opt, obs, value_maps)
    assert loss is not None and np.isfinite(loss)


def test_replay_buffer_and_train_worker(model_dims: ModelDimensions) -> None:
    replay = ReplayBuffer(size=10)
    assert len(replay) == 0

    policy = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)
    target = WorkerTransformer(model_dims.tile_dim, model_dims.context_dim)
    target.load_state_dict(policy.state_dict())
    opt = optim.Adam(policy.parameters(), lr=1e-3)

    assert train_worker(policy, target, opt, replay, batch_size=4) is None

    for i in range(6):
        mask = np.zeros(len(WORKER_ACTIONS), dtype=bool)
        mask[0] = True
        mask[1] = True
        replay.add(
            np.zeros((25, model_dims.tile_dim), dtype=np.float32),
            np.zeros(model_dims.context_dim, dtype=np.float32),
            i % 2,
            0.5,
            np.zeros((25, model_dims.tile_dim), dtype=np.float32),
            np.zeros(model_dims.context_dim, dtype=np.float32),
            False,
            mask,
        )

    loss = train_worker(policy, target, opt, replay, batch_size=4)
    assert loss is not None and np.isfinite(loss)

    obs = make_obs(farmer=(2, 2))
    actions = select_worker_actions(
        policy,
        obs,
        np.zeros((1, 25, model_dims.tile_dim), dtype=np.float32),
        np.zeros((1, model_dims.context_dim), dtype=np.float32),
        epsilon=0.0,
    )
    assert len(actions) == 1
    assert 0 <= actions[0] < len(WORKER_ACTIONS)


def test_train_planner_with_teacher_loss_and_nan_guard(model_dims: ModelDimensions) -> None:
    obs = make_obs(day=0, money=3000.0)
    value_maps = build_long_term_value_maps(obs)
    logits = np.zeros((5, 10, 10), dtype=np.float32)

    planner = FarmPlanner(model_dims.planner_state_dim, hidden_dim=model_dims.planner_hidden_dim)
    opt = optim.Adam(planner.parameters(), lr=1e-4)

    traj: list[PlannerTrajectoryRecord] = []
    hidden = planner.initial_hidden()
    for step_idx in range(3):
        state_np = encode_planner_state(obs, np.zeros(128, dtype=np.float32), value_maps)
        state = torch.tensor(state_np, dtype=torch.float32)[None]
        with torch.no_grad():
            out = planner(state, hidden)
        _, action, logp, val = sample_plan_train(out, obs, logits, value_maps, cnn_weight=0.2)
        if step_idx == 0:
            action["ppo_hire_active"] = False
            action["ppo_land_active"] = False
        traj.append(
            {
                "phase": 0,
                "state": state_np,
                "hidden": hidden.detach().cpu().numpy()[0],
                "action": action,
                "logp": logp,
                "value": val,
                "reward": 1.0 + step_idx,
            }
        )
        hidden = out["hidden"].detach()

    loss = train_planner(planner, opt, traj, epochs=2)
    assert loss is not None and np.isfinite(loss)

    # Corrupt planner weights with NaN and verify numerical guard skips update safely
    with torch.no_grad():
        planner.hire_head.weight.fill_(float("nan"))
    assert train_planner(planner, opt, traj, epochs=1) is None


def test_train_grand_planner(model_dims: ModelDimensions) -> None:
    obs = make_obs(day=0)
    value_maps = build_long_term_value_maps(obs)
    grand = GrandPlanner(model_dims.grand_state_dim, hidden=model_dims.grand_hidden_dim)
    opt = optim.Adam(grand.parameters(), lr=1e-4)

    traj: list[GrandTrajectoryRecord] = []
    for i in range(3):
        state_np = encode_grand_state(obs, value_maps)
        traj.append(
            {
                "state": state_np,
                "phase": i % 4,
                "logp": -1.386,
                "value": 0.0,
                "reward": float(i + 1),
            }
        )

    loss = train_grand_planner(grand, opt, traj, epochs=2)
    assert loss is not None and np.isfinite(loss)


def test_compute_epsilon_initial_decay_and_reheat() -> None:
    cfg = TrainingConfig()
    eps0, mode0, cycle_game0 = compute_epsilon(game=0, step=0, global_step=0, config=cfg)
    assert np.isclose(eps0, cfg.eps_start)
    assert mode0 == "INITIAL DECAY"
    assert cycle_game0 == 0

    eps_reheat, mode_reheat, cycle_game_r = compute_epsilon(
        game=cfg.eps_reheat_interval_games,
        step=0,
        global_step=200 * 720,
        config=cfg,
    )
    assert np.isclose(eps_reheat, cfg.eps_reheat)
    assert mode_reheat == "REHEAT #1"
    assert cycle_game_r == 0


def test_hierarchical_trainer_end_to_end_with_mock_env(tmp_path: Path) -> None:
    cfg = TrainingConfig(
        output_dir=tmp_path / "run",
        num_games=4,
        worker_warmup_games=1,
        grand_start_game=2,
        phase_decision_interval=1,
        selfplay_interval=4,
        selfplay_eval_games=2,
        champion_health_games=2,
        save_every_games=2,
        replay_warmup=10,
        batch_size=8,
        worker_train_interval=2,
        target_update_steps=16,
        device="cpu",
        seed=42,
    )
    env_factory = make_env_factory(total_steps=48, p0_money=3600.0, p1_money=3000.0)
    trainer = HierarchicalTrainer(cfg, env_factory=env_factory)
    summaries = trainer.train()

    assert len(summaries) == 4
    assert summaries[0].stage == "SPATIAL + WORKER WARMUP"
    assert summaries[1].stage == "PLANNER TRAINING"
    assert summaries[2].stage == "FULL HIERARCHY"
    assert cfg.latest_checkpoint_path.is_file()
    assert cfg.champion_latest_path.is_file()
    assert not cfg.challenger_temp_path.exists()

    # Resume from saved checkpoint for 1 additional game
    cfg_resume = TrainingConfig(
        output_dir=cfg.output_dir,
        num_games=5,
        worker_warmup_games=1,
        grand_start_game=2,
        selfplay_interval=10,
        champion_health_games=2,
        save_every_games=5,
        device="cpu",
        seed=42,
    )
    resumed = HierarchicalTrainer(cfg_resume, env_factory=env_factory)
    assert resumed.start_game == 4
    assert resumed.champion_snapshot is not None
    resumed_summaries = resumed.train()
    assert len(resumed_summaries) == 1
    assert resumed_summaries[0].game == 5
