"""Automated Kaggle submission archive builder for Kaggriculture."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

from kaggriculture_rl.checkpoints import load_policy_snapshot

REQUIRED_SNAPSHOT_KEYS = ("spatial_net", "planners", "grand_planner", "worker")


def render_submission_main(
    weights_filename: str = "champion_latest.pt",
    *,
    adaptive: bool = True,
    stochastic_policy: bool = True,
    worker_epsilon: float = 0.05,
) -> str:
    """Generate the `main.py` entrypoint script embedded at the archive root."""
    return f'''"""Auto-generated Kaggle submission entrypoint for Kaggriculture RL."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    if "__file__" in globals():
        roots.append(Path(__file__).resolve().parent)
    roots.append(Path.cwd())
    roots.append(Path("/kaggle_simulations/agent"))
    return roots


def _ensure_package_on_path() -> None:
    for root in _candidate_roots():
        if (root / "kaggriculture_rl").is_dir() and str(root) not in sys.path:
            sys.path.insert(0, str(root))


def _resolve_weights_path(filename: str) -> Path:
    for root in _candidate_roots():
        candidate = root / filename
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {{filename!r}} in any search root: {{_candidate_roots()}}"
    )


_ensure_package_on_path()

from kaggriculture_rl.agent import FrozenHierarchyAgent, make_submission_agent  # noqa: E402

_AGENT: FrozenHierarchyAgent | None = None


def agent(obs: dict[str, Any], configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Kaggle Environments agent callable."""
    global _AGENT
    if _AGENT is None:
        weights_path = _resolve_weights_path({weights_filename!r})
        _AGENT = make_submission_agent(
            weights_path,
            adaptive={adaptive!r},
            stochastic_policy={stochastic_policy!r},
            worker_epsilon={worker_epsilon!r},
            device="cpu",
        )
    return _AGENT(obs, configuration)
'''


def export_submission_archive(
    weights_path: str | Path,
    output_archive: str | Path = "submission.tar.gz",
    *,
    weights_filename: str = "champion_latest.pt",
    adaptive: bool = True,
    stochastic_policy: bool = True,
    worker_epsilon: float = 0.05,
) -> Path:
    """Bundle `main.py`, weights, and `kaggriculture_rl/` into a Kaggle `.tar.gz` archive."""
    src_weights = Path(weights_path)
    if not src_weights.is_file():
        raise FileNotFoundError(f"Snapshot weights file not found: {src_weights}")

    snapshot = load_policy_snapshot(src_weights)
    missing = [k for k in REQUIRED_SNAPSHOT_KEYS if k not in snapshot]
    if missing:
        raise ValueError(f"Snapshot at {src_weights} is missing required keys: {missing}")

    package_dir = Path(__file__).resolve().parent
    main_source = render_submission_main(
        weights_filename=weights_filename,
        adaptive=adaptive,
        stochastic_policy=stochastic_policy,
        worker_epsilon=worker_epsilon,
    ).encode("utf-8")

    out_path = Path(output_archive)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tarfile.open(out_path, "w:gz") as tar:
        main_info = tarfile.TarInfo(name="main.py")
        main_info.size = len(main_source)
        tar.addfile(main_info, io.BytesIO(main_source))

        tar.add(src_weights, arcname=weights_filename)

        for py_file in sorted(package_dir.glob("*.py")):
            tar.add(py_file, arcname=f"kaggriculture_rl/{py_file.name}")

    return out_path
