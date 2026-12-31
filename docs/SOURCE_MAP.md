# Documentation source map

This document maps architectural concepts and technical diagrams to the modular `kaggriculture_rl` Python package and records provenance from the original experimentation notebook.

## Modular implementation locations

| Topic | Module |
|---|---|
| Shared TypedDicts and array aliases | [`src/kaggriculture_rl/types.py`](../src/kaggriculture_rl/types.py) |
| Game horizon, crops, regions, roles, `ExpansionConfig`, `TrainingConfig` | [`src/kaggriculture_rl/config.py`](../src/kaggriculture_rl/config.py) |
| Board coordinates, quadrants, shed proximity, worker positions | [`src/kaggriculture_rl/geometry.py`](../src/kaggriculture_rl/geometry.py) |
| Market pricing model, yield forecasts, value maps, `strategic_value` | [`src/kaggriculture_rl/economics.py`](../src/kaggriculture_rl/economics.py) |
| Within-match opponent & price-momentum adaptation (`ArenaAdapter`) | [`src/kaggriculture_rl/adapter.py`](../src/kaggriculture_rl/adapter.py) |
| Spatial board, planner, grand-planner, and worker encoders | [`src/kaggriculture_rl/encoding.py`](../src/kaggriculture_rl/encoding.py) |
| `SpatialFarmCNN`, `FarmPlanner`, `PlannerExperts`, `GrandPlanner`, `WorkerTransformer` | [`src/kaggriculture_rl/models.py`](../src/kaggriculture_rl/models.py) |
| Legal worker masks, action translation, expansion floor, market execution | [`src/kaggriculture_rl/actions.py`](../src/kaggriculture_rl/actions.py) |
| `FarmPlan`, spatial targets, warm-up plan, PPO/deterministic sampling | [`src/kaggriculture_rl/planning.py`](../src/kaggriculture_rl/planning.py) |
| Shaped worker rewards and terminal cash-margin reward | [`src/kaggriculture_rl/rewards.py`](../src/kaggriculture_rl/rewards.py) |
| `ReplayBuffer`, CNN/DQN/PPO updates, epsilon schedule, `HierarchicalTrainer` | [`src/kaggriculture_rl/training.py`](../src/kaggriculture_rl/training.py) |
| Policy snapshot & training checkpoint I/O and dimension inference | [`src/kaggriculture_rl/checkpoints.py`](../src/kaggriculture_rl/checkpoints.py) |
| Frozen hierarchical inference agent (`FrozenHierarchyAgent`) | [`src/kaggriculture_rl/agent.py`](../src/kaggriculture_rl/agent.py) |
| Starter health checks and alternating-seat challenger evaluation | [`src/kaggriculture_rl/evaluation.py`](../src/kaggriculture_rl/evaluation.py) |
| Automated Kaggle `submission.tar.gz` archive builder | [`src/kaggriculture_rl/submission.py`](../src/kaggriculture_rl/submission.py) |
| CLI (`train`, `eval`, `inspect`, `export`) | [`src/kaggriculture_rl/cli.py`](../src/kaggriculture_rl/cli.py) |
| Experimentation notebook (Colab `30day_expansion_v2`) | [`notebooks/Kaggriculture_30day_expansion.ipynb`](../notebooks/Kaggriculture_30day_expansion.ipynb) |
| GitHub Linguist language-stat overrides (excludes `.ipynb`) | [`.gitattributes`](../.gitattributes) |

## Checkpoint compatibility

All PyTorch modules preserve the exact layer names and tensor dimensions from the `30day_expansion_v2` experimentation notebook:

- Spatial board input: `17 x 10 x 10` -> embedding `128`, crop logits `5 x 10 x 10`
- Phase planner state: `182` -> hidden `256`
- Grand planner state: `29` -> hidden `128` -> `4` phases
- Worker transformer: `25` tile tokens (`18` dims) + context token (`289` dims) -> `14` Q-values

Existing `.pt` snapshots and training checkpoints load directly without weight conversion.

## Behavioral notes retained across refactoring

- Training and `FrozenHierarchyAgent` retain their distinct grand-phase selection cadences (10-day/shop-change checkpoints during training vs. daily selection in frozen inference).
- Market counters record emitted orders, not confirmed state mutations.
- Expansion floors remain gated by available cash after reserves and the 10-order-per-turn cap.
- Both `train_planner()` and `train_grand_planner()` guard against non-finite outputs, losses, and gradient norms, and clamp importance log-ratios to `[-20, 20]`.

## External references

- [Kaggle Environments](https://github.com/Kaggle/kaggle-environments)
- [Kaggriculture agent guide](https://github.com/Kaggle/kaggle-environments/blob/master/kaggle_environments/envs/kaggriculture/AGENTS.md)
- [PyTorch `torch.load` documentation](https://docs.pytorch.org/docs/stable/generated/torch.load.html)

## Graphics

The banner uses illustrative generated artwork, not a game screenshot. All four technical diagrams under `docs/assets/` (SVG and PNG) are generated from editable Graphviz sources under `docs/diagrams/`:

```bash
dot -Tsvg docs/diagrams/model-architecture.dot -o docs/assets/model-architecture.svg
```
