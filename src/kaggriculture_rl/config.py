"""Game constants, economic parameters, and training configuration dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from kaggriculture_rl.types import Coord, CropSpec, MarketParams

# ---------------------------------------------------------------------------
# Game horizon & board constants
# ---------------------------------------------------------------------------

BOARD_SIZE: int = 10
DAYS_PER_GAME: int = 30
TURNS_PER_DAY: int = 24
TURNS_PER_GAME: int = DAYS_PER_GAME * TURNS_PER_DAY

CROPS: tuple[str, ...] = (
    "WHEAT",
    "CARROT",
    "TOMATO",
    "STRAWBERRY",
    "MELON",
)

REGIONS: tuple[str, ...] = (
    "NW",
    "NE",
    "SW",
    "SE",
)

ROLES: tuple[str, ...] = (
    "MAINTAIN",
    "PLANT",
    "HARVEST",
    "CLEAR",
    "LOGISTICS",
)

MAX_HANDS: int = 4
MAX_WORKERS: int = MAX_HANDS + 1
NUM_PHASES: int = 4

# ---------------------------------------------------------------------------
# Crop specifications
# ---------------------------------------------------------------------------

CROP_SPECS: dict[str, CropSpec] = {
    "WHEAT": {
        "seed": 10,
        "first_yield_day": 2,
        "max_yield_day": 4,
        "interval": 0,
        "max_yield": 6,
        "ongoing": False,
    },
    "CARROT": {
        "seed": 20,
        "first_yield_day": 2,
        "max_yield_day": 3,
        "interval": 0,
        "max_yield": 4,
        "ongoing": False,
    },
    "TOMATO": {
        "seed": 50,
        "first_yield_day": 8,
        "max_yield_day": 8,
        "interval": 1,
        "max_yield": 4,
        "ongoing": True,
    },
    "STRAWBERRY": {
        "seed": 100,
        "first_yield_day": 10,
        "max_yield_day": 10,
        "interval": 2,
        "max_yield": 4,
        "ongoing": True,
    },
    "MELON": {
        "seed": 80,
        "first_yield_day": 10,
        "max_yield_day": 12,
        "interval": 0,
        "max_yield": 6,
        "ongoing": False,
    },
}

# ---------------------------------------------------------------------------
# Market parameters (used for future price estimation; live prices come from obs)
# ---------------------------------------------------------------------------

MARKET_I0: int = 10_000

MARKET_PARAMS: dict[str, MarketParams] = {
    "WHEAT": {
        "base": 25.0,
        "T": 400.0,
        "below_func": "sqrt",
        "below_target": 0.80,
        "above_func": "log",
        "above_target": 0.20,
    },
    "CARROT": {
        "base": 35.0,
        "T": 450.0,
        "below_func": "hinge",
        "below_target": 1.00,
        "above_func": "sqrt",
        "above_target": 0.70,
    },
    "TOMATO": {
        "base": 60.0,
        "T": 200.0,
        "below_func": "hinge",
        "below_target": 0.40,
        "above_func": "sqrt",
        "above_target": 0.60,
    },
    "STRAWBERRY": {
        "base": 120.0,
        "T": 100.0,
        "below_func": "sqrt",
        "below_target": 0.70,
        "above_func": "linear",
        "above_target": 1.60,
    },
    "MELON": {
        "base": 250.0,
        "T": 300.0,
        "below_func": "log",
        "below_target": 0.20,
        "above_func": "sq",
        "above_target": 3.60,
    },
}

# ---------------------------------------------------------------------------
# Town / shop demand
# ---------------------------------------------------------------------------

SHOPS: tuple[str, ...] = (
    "BAKERY",
    "PIZZA_SHOP",
    "BRUNCH_SPOT",
    "YARN_STORE",
    "ICE_CREAM_SHOP",
    "PET_CAFE",
    "SMOOTHIE_SHOP",
    "FARMERS_MARKET",
)

SHOP_PRODUCTS: dict[str, tuple[str, ...]] = {
    "BAKERY": ("EGG", "WHEAT"),
    "PIZZA_SHOP": ("MILK", "TOMATO", "WHEAT"),
    "BRUNCH_SPOT": ("EGG", "WHEAT", "STRAWBERRY"),
    "YARN_STORE": ("WOOL",),
    "ICE_CREAM_SHOP": ("STRAWBERRY", "MILK", "WHEAT"),
    "PET_CAFE": ("CARROT",),
    "SMOOTHIE_SHOP": ("STRAWBERRY", "MILK"),
    "FARMERS_MARKET": ("WHEAT", "CARROT", "TOMATO", "STRAWBERRY"),
}

# ---------------------------------------------------------------------------
# Farm geometry
# ---------------------------------------------------------------------------

REGION_BOUNDS: dict[int, tuple[int, int, int, int]] = {
    0: (0, 5, 0, 5),  # NW
    1: (5, 10, 0, 5),  # NE
    2: (0, 5, 5, 10),  # SW
    3: (5, 10, 5, 10),  # SE
}

SHED_ACCESS: tuple[Coord, ...] = (
    (4, 4),
    (5, 4),
    (4, 5),
    (5, 5),
)

LAND_VALUE: dict[str, int] = {
    "NW": 0,
    "NE": 1000,
    "SW": 2000,
    "SE": 4000,
}

# ---------------------------------------------------------------------------
# Worker action space & tile encoding dimensions
# ---------------------------------------------------------------------------

WORKER_ACTIONS: tuple[tuple[str, str | None], ...] = (
    ("PASS", None),
    ("NORTH", None),
    ("SOUTH", None),
    ("EAST", None),
    ("WEST", None),
    ("WATER", None),
    ("HARVEST", None),
    ("DIG", None),
    ("PLANT", "WHEAT"),
    ("PLANT", "CARROT"),
    ("PLANT", "TOMATO"),
    ("PLANT", "STRAWBERRY"),
    ("PLANT", "MELON"),
    ("PLACE", None),
)

SPATIAL_CHANNELS: int = 17
SPATIAL_EMBED_DIM: int = 128

WORKER_TILE_TYPES: tuple[str, ...] = ("EMPTY", "LOCKED", "WEED", *CROPS)
WORKER_TILE_DIM: int = len(WORKER_TILE_TYPES) + 10

# ---------------------------------------------------------------------------
# Economic heuristic & expansion defaults
# ---------------------------------------------------------------------------

ACTION_OPPORTUNITY_COST: float = 2.0
MAINTENANCE_TRAVEL_FACTOR: float = 0.20
MARKET_DEMAND_CONFIDENCE: float = 0.25
SELF_MARKET_IMPACT: float = 0.50
INVALID_PLANT_VALUE: float = -1_000_000.0

MIN_CASH_RESERVE: float = 500.0
MAX_SEED_SPEND_FRACTION: float = 0.25

FORCED_MIN_DAILY_HANDS: int = 2
FORCED_MIN_REGIONS: int = 3
FORCED_LAND_LAST_DAY: int = 18
FORCED_LAND_CASH_RESERVE: float = 750.0
LAND_PURCHASE_PRICES: tuple[float, ...] = (1000.0, 2000.0, 4000.0)
FARM_HAND_COST_MULT: float = 1.0


@dataclass(frozen=True)
class ExpansionConfig:
    """Configuration controlling the expansion floor and market budgeting."""

    min_daily_hands: int = FORCED_MIN_DAILY_HANDS
    min_regions: int = FORCED_MIN_REGIONS
    forced_land_last_day: int = FORCED_LAND_LAST_DAY
    forced_land_cash_reserve: float = FORCED_LAND_CASH_RESERVE
    min_cash_reserve: float = MIN_CASH_RESERVE
    max_seed_spend_fraction: float = MAX_SEED_SPEND_FRACTION
    land_purchase_prices: tuple[float, ...] = LAND_PURCHASE_PRICES
    farm_hand_cost_mult: float = FARM_HAND_COST_MULT
    max_orders_per_turn: int = 10


DEFAULT_EXPANSION_CONFIG = ExpansionConfig()


@dataclass
class TrainingConfig:
    """All hyperparameters, paths, and schedules for a training run."""

    output_dir: Path = field(default_factory=lambda: Path("runs/30day_expansion_v2"))
    num_games: int = 100_000
    resume_training: bool = True
    seed: int | None = None
    device: str | None = None

    # Curriculum
    worker_warmup_games: int = 10
    grand_start_game: int = 30
    phase_decision_interval: int = 10

    # Self-play ladder & champion gates
    selfplay_interval: int = 100
    selfplay_eval_games: int = 8
    promotion_win_rate: float = 0.58
    promotion_min_score: float = 100.0
    frozen_stochastic_policy: bool = True
    frozen_worker_epsilon: float = 0.05
    selfplay_debug: bool = True
    champion_health_games: int = 4

    # Checkpointing
    save_every_games: int = 25

    # Worker DQN & exploration schedule
    replay_capacity: int = 150_000
    batch_size: int = 128
    replay_warmup: int = 1000
    worker_train_interval: int = 4
    target_update_steps: int = 2000
    worker_gamma: float = 0.99
    eps_start: float = 0.60
    eps_end: float = 0.05
    eps_decay_steps: int = 100_000
    eps_reheat: float = 0.25
    eps_reheat_interval_games: int = 200
    eps_reheat_decay_steps: int = 100_000

    # CNN / heuristic blend
    cnn_max_weight: float = 0.85
    cnn_blend_steps: int = 150_000
    spatial_temperature: float = 30.0

    # Planners & optimizers
    planner_hidden_dim: int = 256
    grand_hidden_dim: int = 128
    worker_d_model: int = 128
    spatial_lr: float = 1e-4
    worker_lr: float = 5e-4
    planner_lr: float = 1e-4
    grand_lr: float = 1e-4
    planner_gamma: float = 0.995
    planner_clip: float = 0.20
    planner_epochs: int = 4
    planner_teacher_weight: float = 0.10
    grand_gamma: float = 0.99
    grand_clip: float = 0.20
    grand_epochs: int = 4

    # Expansion floor & budgeting
    expansion: ExpansionConfig = field(default_factory=ExpansionConfig)

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def champion_dir(self) -> Path:
        return self.output_dir / "champions"

    @property
    def arena_dir(self) -> Path:
        return self.output_dir / "arena"

    @property
    def latest_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "latest.pt"

    @property
    def champion_latest_path(self) -> Path:
        return self.champion_dir / "champion_latest.pt"

    @property
    def challenger_temp_path(self) -> Path:
        return self.champion_dir / "challenger_temp.pt"

    def ensure_dirs(self) -> None:
        """Create run output directories if they do not already exist."""
        for folder in (self.output_dir, self.checkpoint_dir, self.champion_dir, self.arena_dir):
            folder.mkdir(parents=True, exist_ok=True)
