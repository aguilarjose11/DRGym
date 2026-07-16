"""Grid Stress Calculator component.

This module computes indicators of grid stress level based on
aggregate demand, wholesale prices, and weather conditions.
"""

from typing import Dict

import numpy as np


class GridStressCalculator:
    """Calculator for grid stress indicators.

    Computes normalized stress metrics based on:
    - Demand level relative to threshold
    - Price level relative to threshold
    - Temperature extremes (thermal stress)

    These are aggregate proxies for grid stress; future versions
    could incorporate network topology and power flow analysis.
    """

    def __init__(
        self,
        demand_threshold: float = 100.0,
        price_threshold: float = 0.20,
        temperature_high: float = 35.0,
        temperature_low: float = 0.0,
        demand_weight: float = 0.4,
        price_weight: float = 0.4,
        thermal_weight: float = 0.2,
        verbose: int = 0,
    ):
        """Initialize the grid stress calculator.

        Args:
            demand_threshold: High demand level triggering stress (kWh).
            price_threshold: High price level indicating stress ($/kWh).
            temperature_high: High temperature threshold (Celsius).
            temperature_low: Low temperature threshold (Celsius).
            demand_weight: Weight for demand stress in composite.
            price_weight: Weight for price stress in composite.
            thermal_weight: Weight for thermal stress in composite.
        """
        self.demand_threshold = demand_threshold
        self.price_threshold = price_threshold
        self.temperature_high = temperature_high
        self.temperature_low = temperature_low

        # Weights for composite stress (should sum to 1)
        total_weight = demand_weight + price_weight + thermal_weight
        self.demand_weight = demand_weight / total_weight
        self.price_weight = price_weight / total_weight
        self.thermal_weight = thermal_weight / total_weight
        self.verbose = verbose

    def compute_stress(
        self,
        aggregate_demand: float,
        wholesale_price: float,
        temperature: float,
    ) -> Dict[str, float]:
        """Compute grid stress indicators.

        Args:
            aggregate_demand: Total demand across buildings (kWh).
            wholesale_price: Current wholesale price ($/kWh).
            temperature: Ambient temperature (Celsius).

        Returns:
            Dictionary of stress indicators:
                - demand_stress: [0, 1] normalized demand level
                - price_stress: [0, 1] normalized price level
                - thermal_stress: [0, 1] based on extreme temperatures
                - overall_stress: [0, 1] composite metric
        """
        # Demand stress: sigmoid function centered at threshold
        demand_stress = self._sigmoid_stress(
            aggregate_demand,
            self.demand_threshold,
            steepness=0.05,
        )

        # Price stress: sigmoid function centered at threshold
        price_stress = self._sigmoid_stress(
            wholesale_price,
            self.price_threshold,
            steepness=20.0,
        )

        # Thermal stress: high if temperature is extreme (hot or cold)
        thermal_stress = self._compute_thermal_stress(temperature)

        # Composite overall stress
        overall_stress = (
            self.demand_weight * demand_stress
            + self.price_weight * price_stress
            + self.thermal_weight * thermal_stress
        )

        return {
            "demand_stress": float(demand_stress),
            "price_stress": float(price_stress),
            "thermal_stress": float(thermal_stress),
            "overall_stress": float(overall_stress),
        }

    def _sigmoid_stress(
        self,
        value: float,
        threshold: float,
        steepness: float = 1.0,
    ) -> float:
        """Compute sigmoid stress function.

        Args:
            value: Current value.
            threshold: Threshold at which stress = 0.5.
            steepness: How quickly stress rises around threshold.

        Returns:
            Stress level in [0, 1].
        """
        return 1 / (1 + np.exp(-steepness * (value - threshold)))

    def _compute_thermal_stress(self, temperature: float) -> float:
        """Compute thermal stress based on temperature extremes.

        Args:
            temperature: Current temperature (Celsius).

        Returns:
            Thermal stress level in [0, 1].
        """
        # Comfort zone is between thresholds
        if self.temperature_low < temperature < self.temperature_high:
            # Within comfort zone - compute distance from edges
            comfort_mid = (self.temperature_low + self.temperature_high) / 2
            comfort_range = (self.temperature_high - self.temperature_low) / 2
            distance_from_mid = abs(temperature - comfort_mid)
            # Low stress near middle, increasing toward edges
            return (distance_from_mid / comfort_range) ** 2 * 0.3
        elif temperature >= self.temperature_high:
            # Hot stress
            excess = temperature - self.temperature_high
            return min(1.0, 0.3 + 0.7 * (excess / 10))
        else:
            # Cold stress
            deficit = self.temperature_low - temperature
            return min(1.0, 0.3 + 0.7 * (deficit / 10))

    def get_stress_summary(
        self,
        stress_history: list,
    ) -> Dict[str, float]:
        """Compute summary statistics over stress history.

        Args:
            stress_history: List of stress dictionaries from compute_stress.

        Returns:
            Summary statistics.
        """
        if not stress_history:
            return {
                "mean_overall": 0.0,
                "max_overall": 0.0,
                "high_stress_hours": 0,
            }

        overall_stresses = [s["overall_stress"] for s in stress_history]
        return {
            "mean_overall": float(np.mean(overall_stresses)),
            "max_overall": float(np.max(overall_stresses)),
            "high_stress_hours": int(sum(1 for s in overall_stresses if s > 0.7)),
        }
