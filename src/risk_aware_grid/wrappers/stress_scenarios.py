"""Adversarial / Stress Scenario Wrapper.

Gymnasium wrapper that injects testable adversarial conditions into the
Risk-Aware Grid Environment by modifying component state before each step.

Supports three scenario types:
    - price_spike_storm: Elevated spike probability and magnitude
    - heat_wave: Sustained high temperatures
    - demand_surge: Scaled-up building loads
"""

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np

from risk_aware_grid.env import DemandResponseEnv


class AdversarialScenarioWrapper(gym.Wrapper):
    """Wrapper that injects adversarial stress scenarios into the environment.

    Modifies environment component state before each step to simulate
    extreme operating conditions for robustness testing.
    """

    # Default parameters per scenario type
    SCENARIO_DEFAULTS = {
        "price_spike_storm": {
            "spike_probability": 0.3,
            "spike_magnitude_range": (0.4, 0.8),
        },
        "heat_wave": {
            "temperature_override": 42.0,
        },
        "demand_surge": {
            "demand_scale_factor": 2.0,
        },
    }

    def __init__(
        self,
        env: DemandResponseEnv,
        scenario: str,
        scenario_params: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the adversarial scenario wrapper.

        Args:
            env: The base DemandResponseEnv to wrap.
            scenario: Scenario type ('price_spike_storm', 'heat_wave',
                      or 'demand_surge').
            scenario_params: Optional overrides for scenario parameters.

        Raises:
            ValueError: If scenario type is unknown.
        """
        super().__init__(env)
        if scenario not in self.SCENARIO_DEFAULTS:
            raise ValueError(
                f"Unknown scenario '{scenario}'. "
                f"Choose from: {list(self.SCENARIO_DEFAULTS.keys())}"
            )
        self.scenario = scenario
        self.params = {**self.SCENARIO_DEFAULTS[scenario]}
        if scenario_params:
            self.params.update(scenario_params)

        # Store original values to restore on reset
        self._original_spike_prob: Optional[float] = None
        self._original_spike_range: Optional[tuple] = None

    def reset(self, **kwargs) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and prepare scenario modifications."""
        obs, info = self.env.reset(**kwargs)

        # Apply persistent modifications for price_spike_storm
        if self.scenario == "price_spike_storm":
            mm = self.unwrapped.market_model
            self._original_spike_prob = mm.spike_probability
            self._original_spike_range = mm.spike_magnitude_range
            mm.spike_probability = self.params["spike_probability"]
            mm.spike_magnitude_range = self.params["spike_magnitude_range"]

        info["scenario"] = self.scenario
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply scenario modifications, then step the environment."""
        base_env = self.unwrapped

        if self.scenario == "heat_wave":
            # Override building simulator temperature
            base_env.building_sim._temperature = self.params["temperature_override"]

        elif self.scenario == "demand_surge":
            # Scale up building demands before step
            scale = self.params["demand_scale_factor"]
            base_env.building_sim._current_demands *= scale
            base_env.building_sim._baseline_consumption *= scale

        obs, reward, terminated, truncated, info = self.env.step(action)
        info["scenario"] = self.scenario
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """Restore original parameters and close."""
        if self.scenario == "price_spike_storm" and self._original_spike_prob is not None:
            mm = self.unwrapped.market_model
            mm.spike_probability = self._original_spike_prob
            mm.spike_magnitude_range = self._original_spike_range
        super().close()
