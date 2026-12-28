"""Within-game opponent and market-momentum adapter."""

from __future__ import annotations

import numpy as np

from kaggriculture_rl.config import CROPS, INVALID_PLANT_VALUE
from kaggriculture_rl.types import FloatArray, Observation


class ArenaAdapter:
    """Tracks EMA statistics of opponent crop mix and market price trends within a game.

    Neural weights stay frozen during evaluation while this adapter shifts the heuristic
    long-term value maps away from opponent-crowded crops and toward rising-price crops.
    """

    def __init__(self, alpha: float = 0.15) -> None:
        self.alpha: float = float(alpha)
        self.opponent_crop_ema: FloatArray = np.zeros(len(CROPS), dtype=np.float32)
        self.price_ema: FloatArray = np.zeros(len(CROPS), dtype=np.float32)
        self.price_trend: FloatArray = np.zeros(len(CROPS), dtype=np.float32)
        self.initialized: bool = False

    def update(self, obs: Observation) -> None:
        """Update opponent crop-mix and market-price EMAs from the current observation."""
        player = int(obs["player"])
        opponent = obs["farms"][1 - player]

        crop_counts = np.zeros(len(CROPS), dtype=np.float32)
        for row in opponent["tiles"]:
            for tile in row:
                if not isinstance(tile, dict) or tile.get("kind") != "PLANT":
                    continue
                crop = tile.get("crop")
                if isinstance(crop, str) and crop in CROPS:
                    crop_counts[CROPS.index(crop)] += 1.0

        # Normalize relative to one 5x5 quadrant.
        crop_counts /= 25.0

        prices = obs.get("market", {}).get("prices", {})
        price_vector = np.asarray(
            [float(prices.get(crop, 0.0)) for crop in CROPS],
            dtype=np.float32,
        )

        if not self.initialized:
            self.opponent_crop_ema = crop_counts
            self.price_ema = price_vector
            self.initialized = True
        else:
            alpha = self.alpha
            self.opponent_crop_ema = (1.0 - alpha) * self.opponent_crop_ema + alpha * crop_counts
            old_price_ema = self.price_ema.copy()
            self.price_ema = (1.0 - alpha) * self.price_ema + alpha * price_vector
            self.price_trend = self.price_ema - old_price_ema

    def adjust_value_maps(self, value_maps: FloatArray) -> FloatArray:
        """Return a copy of `value_maps` adjusted for opponent supply pressure and price trend."""
        adjusted: FloatArray = value_maps.copy()
        threshold = INVALID_PLANT_VALUE / 2.0

        for crop_i in range(len(CROPS)):
            valid = adjusted[crop_i] > threshold
            opponent_pressure = float(self.opponent_crop_ema[crop_i])
            price_momentum = float(self.price_trend[crop_i])
            adjustment = -40.0 * opponent_pressure + 0.50 * price_momentum
            adjusted[crop_i][valid] += adjustment

        return adjusted
