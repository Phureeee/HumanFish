"""Configuration and rating-band presets for HumanFish."""

from __future__ import annotations

from dataclasses import dataclass, replace
import os


@dataclass(frozen=True)
class HumanFishConfig:
    """Parameters governing objective strength, naturalness, fear, and errors."""

    target_elo: int = 1500
    stockfish_path: str = os.environ.get("STOCKFISH_PATH", "stockfish")

    # Search configuration
    multipv: int = 8
    shallow_depth: int = 4
    deep_depth: int = 12
    threads: int = 1
    hash_mb: int = 64

    # Scoring weights:
    # Score(m) = alpha_wdl * WDL(m) + beta_natural * log P_human(m | s) - gamma_fear * Fear(m)
    alpha_wdl: float = 3.2
    beta_natural: float = 1.0
    gamma_fear: float = 0.85

    # Fear sub-weights (combined inside compute_move_fear)
    fear_margin_weight: float = 0.45
    fear_horizon_weight: float = 0.30
    fear_tension_weight: float = 0.25

    # Sampling / human error dynamics
    temperature: float = 0.55
    complexity_temp_scale: float = 0.25
    time_pressure_threshold_s: float = 30.0
    time_pressure_temp_boost: float = 0.35

    # Behavioral pacing
    simulate_think_time: bool = False
    seed: int | None = None

    def with_overrides(self, **kwargs: object) -> "HumanFishConfig":
        return replace(self, **kwargs)


PRESETS: dict[int, HumanFishConfig] = {
    1200: HumanFishConfig(
        target_elo=1200,
        multipv=10,
        shallow_depth=2,
        deep_depth=8,
        alpha_wdl=2.0,
        beta_natural=1.35,
        gamma_fear=1.10,
        temperature=0.80,
        complexity_temp_scale=0.35,
    ),
    1500: HumanFishConfig(
        target_elo=1500,
        multipv=8,
        shallow_depth=4,
        deep_depth=10,
        alpha_wdl=3.0,
        beta_natural=1.10,
        gamma_fear=0.90,
        temperature=0.58,
        complexity_temp_scale=0.28,
    ),
    1800: HumanFishConfig(
        target_elo=1800,
        multipv=8,
        shallow_depth=5,
        deep_depth=12,
        alpha_wdl=4.0,
        beta_natural=0.90,
        gamma_fear=0.75,
        temperature=0.42,
        complexity_temp_scale=0.22,
    ),
    2200: HumanFishConfig(
        target_elo=2200,
        multipv=6,
        shallow_depth=6,
        deep_depth=14,
        alpha_wdl=5.2,
        beta_natural=0.65,
        gamma_fear=0.55,
        temperature=0.28,
        complexity_temp_scale=0.16,
    ),
    2600: HumanFishConfig(
        target_elo=2600,
        multipv=5,
        shallow_depth=8,
        deep_depth=16,
        alpha_wdl=6.5,
        beta_natural=0.40,
        gamma_fear=0.35,
        temperature=0.16,
        complexity_temp_scale=0.10,
    ),
}


def config_for_elo(elo: int, **overrides: object) -> HumanFishConfig:
    """Return the nearest Elo preset with optional overrides applied."""
    nearest = min(PRESETS, key=lambda key: abs(key - elo))
    return PRESETS[nearest].with_overrides(target_elo=elo, **overrides)
