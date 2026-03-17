"""Uniform Credit Policy baseline.

This baseline policy issues a fixed credit amount regardless of state.
"""

import numpy as np


class UniformCreditPolicy:
    """Baseline policy that issues constant credit.

    Issues the same credit amount at every timestep,
    regardless of current state.
    """

    def __init__(self, credit_amount: float = 0.05):
        """Initialize the uniform credit policy.

        Args:
            credit_amount: Fixed credit to issue ($/kWh).
        """
        self.credit_amount = credit_amount

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action (constant credit).

        Args:
            observation: Current observation (unused).

        Returns:
            Action array with fixed credit amount.
        """
        return np.array([self.credit_amount], dtype=np.float32)

    def reset(self) -> None:
        """Reset policy state (no-op for this policy)."""
        pass
