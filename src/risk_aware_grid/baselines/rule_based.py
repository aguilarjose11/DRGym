"""Rule-Based Policy baseline.

This baseline uses simple heuristic rules based on observed state.
"""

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
