"""Configuration loading utilities."""

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration parameters.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config


def get_default_config() -> Dict[str, Any]:
    """Return default configuration dictionary.

    Returns:
        Dictionary with default configuration values.
    """
    return {
        "mode": "hourly",
        "num_buildings": 5,
        "episode_length_days": 1,
        "timesteps_per_day": 24,
        "start_date": "2019-01-01",
        "c_max": 0.10,
        "retail_price": 0.15,
        "daily_budget_mean": 100.0,
        "daily_budget_std": 20.0,
        "acceptance_probability": 0.7,
        "reduction_mean": 0.15,
        "reduction_std": 0.05,
        "alpha_revenue": 0.3,
        "alpha_welfare": 0.5,
        "alpha_stress": 0.2,
        "cvar_alpha": 0.95,
        "cvar_weight": 0.3,
        "demand_stress_threshold": 100.0,
        "price_stress_threshold": 0.25,
        "temperature_stress_high": 35.0,
        "temperature_stress_low": 0.0,
        "building_data_path": "data/citylearn_data",
        "market_model": "synthetic",
        "historical_iso": None,
        "historical_node": None,
        "historical_start_date": None,
        "historical_end_date": None,
        "seed": 42,
        "random_start": True,
        # Verbosity
        "verbose": 1,
        # Gamma: regime-switching spike model
        "spike_model": "regime_switching",
        "spike_entry_base": 0.005,
        "spike_exit_prob": 0.15,
        "spike_mean_log": 0.4,
        "spike_std_log": 0.8,
        "temp_spike_boost": 0.03,
        "price_ceiling": 9.5,
        # Gamma: heterogeneous customers
        "customer_model_type": "heterogeneous",
        "fatigue_rate": 0.1,
        "min_fatigue_factor": 0.3,
        # Gamma: budget rollover
        "budget_rollover_rate": 0.95,
        # Epsilon: budget overdraft penalty
        # Applied when a single step pushes daily_budget_remaining below zero.
        # The hard-cap (credit_offered=0 when budget<=0) prevents continued
        # spending but cannot stop one step from going slightly negative.
        # 0.0 = disabled (default); recommended starting value: 0.05
        "budget_overdraft_penalty": 0.0,
        # Delta: demand-persistence feedback loop
        # 1.0 = disabled (legacy default); 0.9 = ~7 h half-life (recommended)
        "demand_feedback_decay": 1.0,
        # Delta: price-demand elasticity feedback
        # 0.0 = disabled (default); 0.001 = small realistic feedback
        "price_elasticity_coeff": 0.0,
        "elasticity_ewma_decay": 0.8,
        # Delta: intraday price heteroscedasticity (Weron 2014)
        "heteroscedastic_noise": True,
    }


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two configuration dictionaries.

    Args:
        base: Base configuration dictionary.
        override: Override configuration (values override base).

    Returns:
        Merged configuration dictionary.
    """
    merged = base.copy()
    merged.update(override)
    return merged
