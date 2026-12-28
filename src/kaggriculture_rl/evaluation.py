"""Health checks and head-to-head challenger evaluation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from kaggriculture_rl.agent import FrozenHierarchyAgent
from kaggriculture_rl.config import (
    DEFAULT_EXPANSION_CONFIG,
    TURNS_PER_GAME,
    ExpansionConfig,
)
from kaggriculture_rl.types import ChallengerEvalResult, HealthCheckResult, PolicySnapshot

logger = logging.getLogger(__name__)

EnvFactory = Callable[[dict[str, Any], bool], Any]


def is_bad_agent_status(status: object) -> bool:
    """Return True if an environment agent status indicates ERROR, INVALID, or TIMEOUT."""
    text = str(status).upper()
    return "ERROR" in text or "INVALID" in text or "TIMEOUT" in text


def make_kaggriculture_env(
    configuration: dict[str, Any] | None = None,
    debug: bool = False,
) -> Any:
    """Create a `kaggle_environments` Kaggriculture environment instance."""
    try:
        from kaggle_environments import make
    except ImportError as exc:
        raise ImportError(
            "kaggle-environments is required to run Kaggriculture episodes. "
            "Install it with `pip install 'kaggriculture-rl[env]'` "
            "or `pip install kaggle-environments`."
        ) from exc

    env_config = {"episodeSteps": TURNS_PER_GAME}
    if configuration is not None:
        env_config.update(configuration)
    return make("kaggriculture", configuration=env_config, debug=debug)


def validate_snapshot_vs_starter(
    snapshot: PolicySnapshot,
    planner_state_dim: int | None = None,
    grand_state_dim: int | None = None,
    context_dim: int | None = None,
    *,
    num_games: int = 4,
    min_score: float = 100.0,
    adaptive: bool = True,
    stochastic_policy: bool = True,
    worker_epsilon: float = 0.05,
    debug: bool = True,
    device: torch.device | str | None = None,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
    env_factory: EnvFactory | None = None,
) -> HealthCheckResult:
    """Run alternating-seat games against `'starter'` to verify a snapshot is healthy."""
    create_env = env_factory or make_kaggriculture_env
    scores: list[float] = []
    errors = 0

    for match in range(num_games):
        candidate = FrozenHierarchyAgent(
            snapshot=snapshot,
            planner_state_dim=planner_state_dim,
            grand_state_dim=grand_state_dim,
            context_dim=context_dim,
            adaptive=adaptive,
            stochastic_policy=stochastic_policy,
            worker_epsilon=worker_epsilon,
            device=device,
            expansion=expansion,
        )

        health_env = create_env({"episodeSteps": TURNS_PER_GAME}, debug)
        if match % 2 == 0:
            health_env.run([candidate, "starter"])
            candidate_player = 0
        else:
            health_env.run(["starter", candidate])
            candidate_player = 1

        final_states = health_env.steps[-1]
        candidate_status = final_states[candidate_player].status
        if is_bad_agent_status(candidate_status):
            errors += 1

        final_obs = final_states[0].observation
        score = float(final_obs["farms"][candidate_player]["money"])
        scores.append(score)

        logger.info(
            "Champion health %d/%d | score=$%,.0f | status=%s",
            match + 1,
            num_games,
            score,
            candidate_status,
        )

    mean_score = float(np.mean(scores)) if scores else 0.0
    return {
        "scores": scores,
        "mean_score": mean_score,
        "error_matches": errors,
        "healthy": errors == 0 and mean_score >= min_score,
    }


def evaluate_challenger(
    challenger_snapshot: PolicySnapshot,
    champion_snapshot: PolicySnapshot,
    planner_state_dim: int | None = None,
    grand_state_dim: int | None = None,
    context_dim: int | None = None,
    *,
    num_games: int = 8,
    adaptive: bool = True,
    stochastic_policy: bool = True,
    worker_epsilon: float = 0.05,
    debug: bool = True,
    device: torch.device | str | None = None,
    expansion: ExpansionConfig = DEFAULT_EXPANSION_CONFIG,
    env_factory: EnvFactory | None = None,
) -> ChallengerEvalResult:
    """Run alternating-seat head-to-head games between two frozen adaptive policies."""
    create_env = env_factory or make_kaggriculture_env

    challenger_scores: list[float] = []
    champion_scores: list[float] = []
    margins: list[float] = []
    wins = 0
    ties = 0
    error_matches = 0

    for match in range(num_games):
        challenger_agent = FrozenHierarchyAgent(
            snapshot=challenger_snapshot,
            planner_state_dim=planner_state_dim,
            grand_state_dim=grand_state_dim,
            context_dim=context_dim,
            adaptive=adaptive,
            stochastic_policy=stochastic_policy,
            worker_epsilon=worker_epsilon,
            device=device,
            expansion=expansion,
        )
        champion_agent = FrozenHierarchyAgent(
            snapshot=champion_snapshot,
            planner_state_dim=planner_state_dim,
            grand_state_dim=grand_state_dim,
            context_dim=context_dim,
            adaptive=adaptive,
            stochastic_policy=stochastic_policy,
            worker_epsilon=worker_epsilon,
            device=device,
            expansion=expansion,
        )

        evaluation_env = create_env({"episodeSteps": TURNS_PER_GAME}, debug)
        if match % 2 == 0:
            evaluation_env.run([challenger_agent, champion_agent])
            challenger_player, champion_player = 0, 1
        else:
            evaluation_env.run([champion_agent, challenger_agent])
            challenger_player, champion_player = 1, 0

        final_states = evaluation_env.steps[-1]
        challenger_status = final_states[challenger_player].status
        champion_status = final_states[champion_player].status
        bad_status = is_bad_agent_status(challenger_status) or is_bad_agent_status(champion_status)

        if bad_status:
            error_matches += 1
            logger.warning(
                "Eval %2d/%d | STATUS ERROR | challenger=%s | champion=%s",
                match + 1,
                num_games,
                challenger_status,
                champion_status,
            )

        final_obs = final_states[0].observation
        farms = final_obs["farms"]
        challenger_score = float(farms[challenger_player]["money"])
        champion_score = float(farms[champion_player]["money"])
        margin = challenger_score - champion_score

        challenger_scores.append(challenger_score)
        champion_scores.append(champion_score)
        margins.append(margin)

        if not bad_status and margin > 0:
            wins += 1
        elif not bad_status and margin == 0:
            ties += 1

        logger.info(
            "Eval %2d/%d | Challenger $%,.0f | Champion $%,.0f | Margin %+,.0f",
            match + 1,
            num_games,
            challenger_score,
            champion_score,
            margin,
        )

    denom = max(1, num_games)
    return {
        "wins": wins,
        "ties": ties,
        "error_matches": error_matches,
        "win_rate": wins / denom,
        "tie_rate": ties / denom,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "mean_challenger_score": float(np.mean(challenger_scores)) if challenger_scores else 0.0,
        "mean_champion_score": float(np.mean(champion_scores)) if champion_scores else 0.0,
        "challenger_scores": challenger_scores,
        "champion_scores": champion_scores,
        "margins": margins,
    }
