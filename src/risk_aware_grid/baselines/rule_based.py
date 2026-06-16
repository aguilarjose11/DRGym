"""Rule-Based Policy baseline.

This baseline uses simple heuristic rules based on observed state.
"""

from collections import deque

import numpy as np


class RuleBasedPolicy:
    """Baseline policy using heuristic rules.

    Issues credits based on current wholesale price and grid stress:
    - High credit when price or stress is high
    - Medium credit when moderately stressed
    - Low credit otherwise
    """

    def __init__(
        self,
        high_price_threshold: float = 0.20,
        high_stress_threshold: float = 0.7,
        medium_price_threshold: float = 0.15,
        high_credit: float = 0.10,
        medium_credit: float = 0.05,
        low_credit: float = 0.02,
    ):
        """Initialize the rule-based policy.

        Args:
            high_price_threshold: Price threshold for high credit.
            high_stress_threshold: Stress threshold for high credit.
            medium_price_threshold: Price threshold for medium credit.
            high_credit: Credit amount for high-stress conditions.
            medium_credit: Credit amount for medium conditions.
            low_credit: Credit amount for normal conditions.
        """
        self.high_price_threshold = high_price_threshold
        self.high_stress_threshold = high_stress_threshold
        self.medium_price_threshold = medium_price_threshold
        self.high_credit = high_credit
        self.medium_credit = medium_credit
        self.low_credit = low_credit

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action based on heuristic rules.

        Observation structure (from env.py):
            Index 3: Wholesale price
            Index 12: Overall grid stress

        Args:
            observation: Current observation vector.

        Returns:
            Action array with credit amount.
        """
        # Extract relevant features from observation
        wholesale_price = observation[3]
        grid_stress = observation[12]

        # Apply rules
        if wholesale_price > self.high_price_threshold or grid_stress > self.high_stress_threshold:
            credit = self.high_credit
        elif wholesale_price > self.medium_price_threshold:
            credit = self.medium_credit
        else:
            credit = self.low_credit

        return np.array([credit], dtype=np.float32)

    def reset(self) -> None:
        """Reset policy state (no-op for this policy)."""
        pass


class BudgetAwareRulePolicy:
    """Rule-based policy that considers remaining budget.

    Extends the basic rule-based policy to also consider
    the remaining budget when deciding credit amounts.
    """

    def __init__(
        self,
        high_price_threshold: float = 0.20,
        high_stress_threshold: float = 0.7,
        high_credit: float = 0.10,
        medium_credit: float = 0.05,
        low_credit: float = 0.02,
        budget_conserve_threshold: float = 0.3,
    ):
        """Initialize the budget-aware policy.

        Args:
            high_price_threshold: Price threshold for high credit.
            high_stress_threshold: Stress threshold for high credit.
            high_credit: Credit amount for high-stress conditions.
            medium_credit: Credit amount for medium conditions.
            low_credit: Credit amount for normal conditions.
            budget_conserve_threshold: Below this budget fraction, reduce credits.
        """
        self.high_price_threshold = high_price_threshold
        self.high_stress_threshold = high_stress_threshold
        self.high_credit = high_credit
        self.medium_credit = medium_credit
        self.low_credit = low_credit
        self.budget_conserve_threshold = budget_conserve_threshold
        self._initial_budget: float = 0.0

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action considering budget constraints.

        Observation structure:
            Index 3: Wholesale price
            Index 12: Overall grid stress
            Index 13: Available budget

        Args:
            observation: Current observation vector.

        Returns:
            Action array with credit amount.
        """
        wholesale_price = observation[3]
        grid_stress = observation[12]
        budget_remaining = observation[13]

        # Track initial budget on first call
        if self._initial_budget == 0.0 and budget_remaining > 0:
            self._initial_budget = budget_remaining

        # Compute budget fraction
        budget_fraction = budget_remaining / self._initial_budget if self._initial_budget > 0 else 1.0

        # Base credit from rules
        if wholesale_price > self.high_price_threshold or grid_stress > self.high_stress_threshold:
            base_credit = self.high_credit
        elif wholesale_price > 0.15:
            base_credit = self.medium_credit
        else:
            base_credit = self.low_credit

        # Reduce credit if budget is low
        if budget_fraction < self.budget_conserve_threshold:
            credit = base_credit * budget_fraction / self.budget_conserve_threshold
        else:
            credit = base_credit

        return np.array([max(0.0, credit)], dtype=np.float32)

    def reset(self) -> None:
        """Reset policy state."""
        self._initial_budget = 0.0


class ForecastAwareBudgetPolicy:
    """Forecast-aware budget allocation baseline.

    Uses the 4-step price forecast already present in the observation vector
    to detect near-term price stress before it arrives. Credits are issued at
    the high rate only when the predicted price maximum within the forecast
    horizon exceeds a rolling percentile threshold of observed prices, and
    the remaining budget is above a configurable reserve floor.

    This is a lightweight planning proxy: it anticipates rather than reacts
    to stress, distinguishing it from the reactive RuleBasedPolicy and
    BudgetAwareRulePolicy baselines.
    """

    def __init__(
        self,
        stress_percentile: float = 0.75,
        history_window: int = 48,
        high_credit: float = 0.10,
        base_credit: float = 0.02,
        budget_reserve_fraction: float = 0.15,
    ):
        """Initialize the forecast-aware budget policy.

        Args:
            stress_percentile: Forecast max must exceed this percentile of
                the rolling price history to trigger high credit (0–1).
            history_window: Number of past price observations used to compute
                the adaptive threshold. Falls back to forecast-only percentile
                until this many observations have been collected.
            high_credit: Credit amount issued when forecast stress is detected
                and budget is above the reserve floor.
            base_credit: Credit amount issued when no forecast stress is
                detected or budget is exhausted.
            budget_reserve_fraction: Fraction of the initial daily budget kept
                in reserve. Credit scales linearly to zero as remaining budget
                approaches this floor.
        """
        self.stress_percentile = stress_percentile
        self.history_window = history_window
        self.high_credit = high_credit
        self.base_credit = base_credit
        self.budget_reserve_fraction = budget_reserve_fraction
        self._price_history: deque = deque(maxlen=history_window)
        self._initial_budget: float = 0.0

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action using forecast-based stress detection.

        Observation structure:
            Index 3:   Wholesale price ($/kWh)
            Index 4-7: 4-step ahead price forecast ($/kWh)
            Index 13:  Available daily budget ($)

        Args:
            observation: Current observation vector.

        Returns:
            Action array with credit rate ($/kWh).
        """
        current_price = float(observation[3])
        forecast = observation[4:8]
        budget_remaining = float(observation[13])

        # Update rolling price history with current observation
        self._price_history.append(current_price)

        # Adaptive threshold: percentile of rolling history once enough data
        # has been collected; otherwise use current price + forecast only.
        if len(self._price_history) >= 4:
            threshold = float(
                np.percentile(list(self._price_history), self.stress_percentile * 100)
            )
        else:
            threshold = float(
                np.percentile(
                    np.concatenate([[current_price], forecast]),
                    self.stress_percentile * 100,
                )
            )

        # Detect forecast stress: does the worst predicted hour exceed threshold?
        forecast_max = float(np.max(forecast))
        is_stressed = forecast_max > threshold

        # Track initial budget on first call after reset
        if self._initial_budget == 0.0 and budget_remaining > 0:
            self._initial_budget = budget_remaining
        budget_fraction = (
            budget_remaining / self._initial_budget if self._initial_budget > 0 else 1.0
        )

        # Credit allocation: scale high credit by how far above the reserve floor
        # the budget is; issue base credit when unstressed or budget is too low.
        if is_stressed and budget_fraction > self.budget_reserve_fraction:
            usable = (budget_fraction - self.budget_reserve_fraction) / (
                1.0 - self.budget_reserve_fraction
            )
            credit = self.high_credit * min(1.0, usable)
        else:
            credit = self.base_credit

        return np.array([max(0.0, credit)], dtype=np.float32)

    def reset(self) -> None:
        """Reset policy state for a new episode."""
        self._price_history.clear()
        self._initial_budget = 0.0
