"""Operational Savings Generator component.

This module simulates the budget available for credit allocation,
derived from Thrust 1 demand response operational savings.
"""

import numpy as np


class OperationalSavingsGenerator:
    """Generator for operational savings budget.

    Simulates the budget available for issuing credits to consumers.
    In the full system, this would be derived from Thrust 1's
    demand response market clearing results.

    For now, uses a synthetic model with daily budget variability.
    """

    def __init__(
        self,
        base_daily_budget: float = 100.0,
        variability: float = 0.2,
        seasonal_amplitude: float = 0.3,
        min_budget: float = 20.0,
        verbose: int = 0,
    ):
        """Initialize the operational savings generator.

        Args:
            base_daily_budget: Mean budget available per day ($).
            variability: Coefficient of variation for daily fluctuations.
            seasonal_amplitude: Amplitude of seasonal variation (fraction).
            min_budget: Minimum budget floor ($).
        """
        self.base_daily_budget = base_daily_budget
        self.variability = variability
        self.seasonal_amplitude = seasonal_amplitude
        self.min_budget = min_budget
        self.verbose = verbose

        self._rng = np.random.default_rng()
        self._current_budget: float = 0.0
        self._budget_history: list[float] = []

    def reset(self, seed: int | None = None) -> None:
        """Reset the generator state.

        Args:
            seed: Optional random seed.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._current_budget = 0.0
        self._budget_history = []

    def get_daily_budget(self, day: int) -> float:
        """Get the budget for a specific day.

        Budget varies with:
        - Seasonal pattern (higher in summer/winter due to more DR potential)
        - Random daily variation

        Args:
            day: Day index (0-indexed).

        Returns:
            Budget available for the day ($).
        """
        # Seasonal component: higher budget in summer (cooling) and winter (heating)
        day_of_year = day % 365
        # Two peaks: winter (day 0) and summer (day 182)
        seasonal_factor = 1 + self.seasonal_amplitude * (
            np.cos(2 * np.pi * day_of_year / 365) ** 2
        )

        # Random daily variation
        noise = self._rng.normal(0, self.variability)

        # Compute budget
        budget = self.base_daily_budget * seasonal_factor * (1 + noise)

        # Apply floor
        budget = max(self.min_budget, budget)

        self._current_budget = budget
        self._budget_history.append(budget)

        return budget

    def update_budget(
        self,
        current_budget: float,
        credits_issued: float,
        timestep: int,
    ) -> float:
        """Update remaining budget after issuing credits.

        Args:
            current_budget: Current remaining budget ($).
            credits_issued: Credits issued this timestep ($ total).
            timestep: Current timestep index.

        Returns:
            Updated remaining budget ($).
        """
        updated = current_budget - credits_issued
        return max(0.0, updated)

    def get_budget_utilization(self, spent: float, total: float) -> float:
        """Compute budget utilization ratio.

        Args:
            spent: Amount spent ($).
            total: Total budget ($).

        Returns:
            Utilization ratio in [0, 1].
        """
        if total <= 0:
            return 0.0
        return min(1.0, spent / total)

    def get_budget_statistics(self) -> dict:
        """Get statistics on budget history.

        Returns:
            Dictionary with budget statistics.
        """
        if not self._budget_history:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

        budgets = np.array(self._budget_history)
        return {
            "mean": float(budgets.mean()),
            "std": float(budgets.std()),
            "min": float(budgets.min()),
            "max": float(budgets.max()),
        }
