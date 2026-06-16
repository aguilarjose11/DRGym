"""No Credit Policy baseline.

This baseline policy never issues credits to consumers.
"""

import numpy as np


class NoCreditPolicy:
    """Baseline policy that never issues credits.

    This represents the default case where no intervention occurs.
    Useful as a lower bound for policy performance.
    """

    def __init__(self):
        """Initialize the no-credit policy."""
        pass

    def select_action(self, observation: np.ndarray) -> np.ndarray:
        """Select action (always zero credit).

        Args:
            observation: Current observation (unused).

        Returns:
            Action array with zero credit.
        """
        return np.array([0.0], dtype=np.float32)

    def reset(self) -> None:
        """Reset policy state (no-op for this policy)."""
        pass
