<p align="center">
  <img src="docs/assets/kaggriculture-banner.png" alt="Kaggriculture RL Agent: hierarchical reinforcement learning for a 30-day farming season" width="100%">
</p>

# Kaggriculture RL Agent

**Plan the farm. Coordinate the workers. Learn through self-play.**

A hierarchical reinforcement-learning agent for the `kaggriculture` environment. The system combines a spatial convolutional network, a strategic phase selector, four recurrent planning experts, and a shared worker transformer. Economic heuristics, legal-action masks, and a budget-aware expansion policy connect neural decisions to executable farming actions.

**30 days / 24 turns per day / 720-turn horizon** &nbsp; | &nbsp; **PyTorch** &nbsp; | &nbsp; **Modular Python package + CLI** &nbsp; | &nbsp; **PPO + DQN + teacher supervision**

[Quick start](#quick-start) · [Repository layout](#repository-layout) · [Architecture](#model-architecture) · [Training](#training-process) · [Expansion](#land-and-worker-expansion) · [CLI & Submission](#cli-and-submission) · [Testing](#testing-and-code-quality) · [Experimentation notebook](#experimentation-notebook) · [Troubleshooting](#troubleshooting)

## Overview

Instead of asking one network to learn every decision at the same timescale, the agent separates strategy, daily planning, and turn-by-turn execution:

- **Grand planner** (`GrandPlanner`) selects a latent policy expert.
- **GRU phase planners** (`PlannerExperts` / `FarmPlanner`) choose daily hiring, land purchases, and a region, role, and crop for each worker slot.
- **Spatial CNN + economic maps** (`SpatialFarmCNN` + `build_long_term_value_maps` + `ArenaAdapter`) score candidate planting tiles and adapt within-match to opponent crop supply and price trends.
- **Worker transformer** (`WorkerTransformer`) selects legal turn-by-turn worker actions, while `planner_market_actions` executes budget-gated market orders.

Training uses a three-stage curriculum and a champion/challenger self-play loop. A challenger replaces the frozen champion only after passing alternating-seat evaluation gates.

This implementation is crop-focused. Its worker action space covers movement, watering, harvesting, clearing weeds, planting five crop types, and depositing inventory. It does **not** implement the environment's full livestock, fertilizer, and construction action space.

## Quick start

### 1. Install the package

Requires Python 3.10+.

```bash
# Editable install with dev tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# Add the Kaggriculture competition environment when running live episodes
pip install -e ".[env,dev]"
```

### 2. Run a local smoke test or training run

```bash
# Quick 2-game local smoke run (verifies execution, not learning quality)
kaggriculture-rl train --output-dir runs/smoke --num-games 2 --no-resume

# Full 30-day self-play training run (resumes checkpoints/latest.pt by default)
kaggriculture-rl train --output-dir runs/30day_expansion_v2 --num-games 100000
```

You can also invoke the CLI via `python -m kaggriculture_rl ...` or the standalone entrypoints (`kaggriculture-train`, `kaggriculture-eval`, `kaggriculture-inspect`, `kaggriculture-export`).

### 3. Run tests and static checks

```bash
pytest
ruff check src tests
mypy src tests
```

## Repository layout

```text
.
├── pyproject.toml                           # Package metadata, CLI scripts, pytest/ruff/mypy config
├── README.md
├── src/
│   └── kaggriculture_rl/
│       ├── __init__.py                      # Public Python API
│       ├── __main__.py                      # `python -m kaggriculture_rl` entrypoint
│       ├── types.py                         # TypedDicts & type aliases
│       ├── config.py                        # Game constants, ExpansionConfig, TrainingConfig
│       ├── geometry.py                      # Coordinates, quadrants, shed & worker accessors
│       ├── economics.py                     # Price curves, yield forecasts, value maps, wealth
│       ├── adapter.py                       # ArenaAdapter (within-game opponent/price EMA)
│       ├── encoding.py                      # Spatial, planner, grand, and worker encoders
│       ├── models.py                        # SpatialFarmCNN, PlannerExperts, GrandPlanner, WorkerTransformer
│       ├── actions.py                       # Legal masks, action translation, expansion floor, market orders
│       ├── planning.py                      # FarmPlan, spatial targeting, warmup & PPO/greedy sampling
│       ├── rewards.py                       # Shaped worker rewards & terminal game reward
│       ├── training.py                      # ReplayBuffer, CNN/DQN/PPO updates, HierarchicalTrainer
│       ├── checkpoints.py                   # Snapshot & resumable training checkpoint I/O
│       ├── agent.py                         # FrozenHierarchyAgent & submission loader
│       ├── evaluation.py                    # Starter health checks & head-to-head challenger eval
│       ├── submission.py                    # Self-contained Kaggle `.tar.gz` archive builder
│       └── cli.py                           # CLI subcommands (train, eval, inspect, export)
├── tests/                                   # Pytest unit test suite (runs without kaggle-environments)
├── notebooks/
│   └── Kaggriculture_30day_expansion.ipynb  # Original Colab experimentation notebook
└── docs/
    ├── SOURCE_MAP.md                        # Module map and provenance notes
    ├── assets/                              # Banner + SVG/PNG technical diagrams
    └── diagrams/                            # Editable Graphviz `.dot` sources
```

Existing `.pt` policy snapshots and training checkpoints produced by the original Colab `30day_expansion_v2` notebook keep identical `state_dict` layer names and keys and load directly into `kaggriculture_rl`.

## Model architecture

![Model architecture: observations feed the spatial CNN and economic maps; a grand planner selects a recurrent expert, whose plans drive worker actions and budgeted market execution.](docs/assets/model-architecture.svg)

*Blue: observations and spatial processing. Purple: neural decision modules. Green: plans and actions. Amber: economic and execution rules. [Editable diagram](docs/diagrams/model-architecture.dot).*

### Neural components

| Component | Input and structure | Output / role |
|---|---|---|
| `SpatialFarmCNN` | `17 x 10 x 10` board tensor; 3 conv layers (`32 -> 64 -> 64`) | 128-dim board embedding + five `10 x 10` crop-logit maps |
| `GrandPlanner` | 29 features; two 128-wide MLP layers | Four phase logits + scalar value estimate |
| `PlannerExperts` | Four `FarmPlanner` experts (`182 -> 256 -> 256 -> GRUCell(256)`) | Desired hand count, land flag, per-slot regions/roles/crops, value |
| `WorkerTransformer` | 25 region-tile tokens (`18` dims) + 1 context token (`289` dims) | 14 action Q-values per active worker |

`WorkerTransformer` uses **3 encoder layers, 4 attention heads, `d_model=128`, and `dim_feedforward=512`**, batched across the farmer and up to four hired hands (5 worker slots total). The four phase IDs are **learned latent experts**, not hard-coded strategy labels.

**Implementation:** [`models.py`](src/kaggriculture_rl/models.py), [`encoding.py`](src/kaggriculture_rl/encoding.py), [`planning.py`](src/kaggriculture_rl/planning.py).

### Economic teacher and spatial targets

`build_long_term_value_maps()` scores candidate crop/tile combinations using estimated revenue, seed cost, travel, watering, harvest, and deposit effort. `ArenaAdapter` adjusts those maps using EMAs of opponent crop supply and market-price momentum.

`SpatialFarmCNN` is trained against soft distributions derived from these maps. Spatial targeting blends standardized economic scores with CNN logits; training ramps the CNN weight toward `0.85`, while `FrozenHierarchyAgent` uses `0.85` directly. Planner inputs receive detached NumPy embeddings, so PPO does not backpropagate end-to-end through the CNN.

### Worker and market actions

The 14 worker choices (`WORKER_ACTIONS`) are:

```text
PASS
NORTH / SOUTH / EAST / WEST
WATER / HARVEST / DIG
PLANT WHEAT / CARROT / TOMATO / STRAWBERRY / MELON
PLACE
```

`worker_mask()` removes illegal actions for the current observation. `PLACE` is converted into a concrete `["PLACE", item, amount]` order depositing the highest-value carried item.

`planner_market_actions()` sells available shed crop inventory first. At hour `0`, it evaluates `BUY_LAND`, `HIRE`, and `BUY_SEED` orders within cash reserves and the 10-order-per-turn cap.

## Training process

![Training process showing the three-stage curriculum, daily CNN/planning updates, per-turn worker transitions, periodic DQN updates, episode-end planner updates, and checkpoint schedules.](docs/assets/training-process.svg)

*[Editable diagram](docs/diagrams/training-process.dot). Game numbers below are human-readable; the training loop uses zero-based indices.*

| Stage | Games | Behavior |
|---|---:|---|
| Spatial + worker warm-up | 1–10 | Train `SpatialFarmCNN` and worker DQN under heuristic daily plans (including expansion floor) |
| Planner training | 11–30 | Enable phase-planner PPO using expert `0` |
| Full hierarchy | 31+ | Copy expert `0` into experts `1..3` at transition and enable `GrandPlanner` PPO |

### Four update clocks

- **Each turn:** update `ArenaAdapter`, encode active workers, select epsilon-greedy legal actions, step the environment, and store worker transitions in `ReplayBuffer`.
- **Each new day:** finalize the previous daily planner record, build adapted economic maps, update `SpatialFarmCNN`, and build a new `FarmPlan`. During full-hierarchy training, `GrandPlanner` replans every 10 days or when unlocked town shops change.
- **During rollout:** once replay reaches `1,000` transitions, run masked smooth-L1 DQN updates every 4 steps (`batch_size=128`) and sync `target_worker` every `2,000` steps.
- **At episode end:** finalize shaped daily/segment rewards + terminal cash-margin signal (`10 * tanh((my - opp) / 5000)`), run PPO updates on phase planners and `GrandPlanner`, run self-play gates every 100 games, and overwrite `checkpoints/latest.pt` every 25 games.

Worker epsilon decays from `0.60` toward `0.05` and reheats to `0.25` every `200` completed games for the active learner only.

### Learning objectives

| Subsystem | Objective |
|---|---|
| `SpatialFarmCNN` | Soft cross-entropy against temperature-scaled economic value maps |
| `WorkerTransformer` | Masked DQN with target network and smooth L1 loss |
| `PlannerExperts` | Clipped PPO + Huber value loss + entropy bonus + capital-action teacher cross-entropy |
| `GrandPlanner` | Clipped PPO + MSE value loss + entropy bonus |

Both `train_planner()` and `train_grand_planner()` clamp log-ratios to `[-20, 20]` and guard against non-finite outputs, losses, or gradient norms before stepping optimizers.

## Land and worker expansion

![Expansion learning diagram: raw capital actions pass through a floor; unchanged components enter PPO and overridden components receive supervised cross-entropy, while actual orders remain budget-gated.](docs/assets/expansion-learning.svg)

*[Editable diagram](docs/diagrams/expansion-learning.dot).*

`ExpansionConfig` (`config.py`) applies a configurable strategic floor so training regularly experiences multi-worker, multi-quadrant farms:

| Setting | Default | Meaning |
|---|---:|---|
| `min_daily_hands` | `2` | Minimum desired daily hired hands (excluding farmer) |
| `min_regions` | `3` | Target total unlocked regions (including `NW`) |
| `forced_land_last_day` | `18` | Last zero-based day (inclusive) on which forced land purchases apply |
| `forced_land_cash_reserve` | `750.0` | Cash buffer required above the next land cost (`1000 / 2000 / 4000`) |
| `min_cash_reserve` | `500.0` | Base reserve retained by `planner_market_actions` |
| `max_seed_spend_fraction` | `0.25` | Seed-spending cap as a fraction of spendable cash |

When `apply_expansion_floor()` overrides a sampled hire or land decision in `sample_plan_train()`, `ppo_hire_active` / `ppo_land_active` is set to `False`: the overridden head is excluded from the PPO ratio and entropy terms and instead receives a supervised cross-entropy teacher loss (`teacher_weight=0.10`).

## Checkpoints and self-play

![Champion lifecycle: the active learner produces resumable checkpoints and inference snapshots; candidates pass starter health checks or head-to-head evaluation before becoming frozen opponents or deployment candidates.](docs/assets/champion-lifecycle.svg)

*[Editable diagram](docs/diagrams/champion-lifecycle.dot).*

Each training run writes into `--output-dir`:

```text
<output-dir>/
├── checkpoints/
│   └── latest.pt                # Overwritten every 25 games (models + optimizers; replay excluded)
├── champions/
│   ├── champion_latest.pt       # Detached CPU inference snapshot of the current champion
│   └── challenger_temp.pt       # Temporary snapshot deleted after evaluation
└── arena/
```

Every `100` games, a candidate snapshot is evaluated:
- **No incumbent champion:** 4 alternating-seat health-check games vs. `"starter"` (`error_matches == 0` and `mean_score >= 100`).
- **Existing champion:** 8 alternating-seat head-to-head games requiring `win_rate >= 0.58`, `mean_margin > 0`, `mean_challenger_score >= 100`, and `error_matches == 0`.

> **Note:** Snapshot loaders use `torch.load(..., weights_only=False)` to remain compatible with metadata-bearing checkpoints. Load only trusted `.pt` files; see the [PyTorch `torch.load` documentation][torch-load].

## Configuration reference

Defaults live in [`TrainingConfig`](src/kaggriculture_rl/config.py) and [`ExpansionConfig`](src/kaggriculture_rl/config.py):

| Control | Default |
|---|---:|
| Game horizon | `30 x 24 = 720` |
| `num_games` | `100000` |
| Replay capacity / batch size | `150000 / 128` |
| Spatial / worker LR | `1e-4 / 5e-4` |
| Phase / grand LR | `1e-4 / 1e-4` |
| Worker / phase / grand discount | `0.99 / 0.995 / 0.99` |
| Phase / grand PPO epochs | `4 / 4` |
| Phase PPO clip / teacher weight | `0.20 / 0.10` |
| CNN blend max / ramp steps | `0.85 / 150000` |
| Worker epsilon start / floor | `0.60 / 0.05` |
| Reheat epsilon / interval | `0.25 / 200 games` |
| Checkpoint / challenger interval | `25 / 100 games` |

## CLI and submission

### Inspect a checkpoint or snapshot

Checks file type, inferred architecture dimensions, parameter counts, and tensor finiteness (no `kaggle-environments` required):

```bash
kaggriculture-rl inspect runs/30day_expansion_v2/champions/champion_latest.pt
kaggriculture-rl inspect runs/30day_expansion_v2/checkpoints/latest.pt --json
```

### Evaluate a snapshot

```bash
# Starter health check (alternating seats)
kaggriculture-rl eval \
  --challenger runs/30day_expansion_v2/champions/champion_latest.pt \
  --num-games 4

# Head-to-head challenger vs. champion
kaggriculture-rl eval \
  --challenger runs/run_b/champions/champion_latest.pt \
  --champion runs/run_a/champions/champion_latest.pt \
  --num-games 8 \
  --json-out eval_results.json
```

### Build and submit a Kaggle archive

`kaggriculture-rl export` packages a tested snapshot, an auto-generated `main.py` (`agent(obs, configuration=None)`), and the matching `kaggriculture_rl/` source modules into a single self-contained `.tar.gz` archive so inference code and weights never drift:

```bash
kaggriculture-rl export \
  --weights runs/30day_expansion_v2/champions/champion_latest.pt \
  --output submission.tar.gz

tar -tzf submission.tar.gz

# Submit with the Kaggle CLI after accepting competition rules:
kaggle competitions submit kaggriculture \
  -f submission.tar.gz -m "30-day hierarchical RL champion"
```

### Python API usage

```python
from kaggle_environments import make
from kaggriculture_rl import make_submission_agent

agent = make_submission_agent("runs/30day_expansion_v2/champions/champion_latest.pt")
env = make("kaggriculture", configuration={"episodeSteps": 720, "turnsPerDay": 24}, debug=True)
env.run([agent, "starter"])
```

## Testing and code quality

Unit tests live under `tests/` and use synthetic observations plus a lightweight mock environment (`FakeKaggricultureEnv`) so the entire suite runs fast on CPU without requiring `kaggle-environments`:

```bash
pytest -v                # Full unit & integration test suite
ruff check src tests     # Linting & import sorting
mypy src tests           # Strict static type checking
```

## Experimentation notebook

The original Colab experimentation workflow is preserved under [`notebooks/Kaggriculture_30day_expansion.ipynb`](notebooks/Kaggriculture_30day_expansion.ipynb). Use the notebook for interactive exploration or Colab/Drive experiments, and use `src/kaggriculture_rl/` and the CLI for reproducible local training, testing, evaluation, and submission packaging.

## Troubleshooting

| Symptom | What to check |
|---|---|
| `ImportError: kaggle-environments is required` | Install the optional environment extra: `pip install -e ".[env]"`. Unit tests and `inspect`/`export` do not require it. |
| `Categorical` receives NaN logits | Run `kaggriculture-rl inspect <path>` to verify `all_finite: true`. Start from a known-good checkpoint or a fresh `--output-dir`. |
| A reported loss is `nan` | `GameSummary` records `nan` when a subsystem had zero updates in that episode (e.g., planner during warm-up). That placeholder differs from NaN tensors. |
| Land or hands do not appear | Check `hour == 0`, cash after `min_cash_reserve`, the 10-order cap, and `forced_land_last_day`. |
| Checkpoint exists but champion does not | Checkpoints save every 25 games; challenger evaluation runs every 100 games and writes `champion_latest.pt` only when promotion gates pass. |
| Existing champion loads despite `--no-resume` | `--no-resume` skips `checkpoints/latest.pt` only. Use a fresh `--output-dir` for an isolated run without an incumbent `champion_latest.pt`. |

## Limitations and notes

- Training runs one environment synchronously; there is no parallel rollout worker pool yet.
- Full-hierarchy training replans `GrandPlanner` every 10 days or on town-shop changes, while `FrozenHierarchyAgent` selects a phase each new day.
- No leaderboard score, win-rate claim, or training curve is asserted in this README; diagrams illustrate architecture and control flow.
- See [`docs/SOURCE_MAP.md`](docs/SOURCE_MAP.md) for module-to-diagram mapping and provenance details.

[env-project]: https://github.com/Kaggle/kaggle-environments
[env-guide]: https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/kaggriculture/AGENTS.md
[torch-load]: https://docs.pytorch.org/docs/stable/generated/torch.load.html
