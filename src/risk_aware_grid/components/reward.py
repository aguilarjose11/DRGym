"""Reward Computer component with CVaR calculation.

This module computes rewards for the RL agent, including:
- Step rewards based on revenue, consumer welfare, and grid stress
- Episode-level CVaR (Conditional Value-at-Risk) over consumer bills
"""

from typing import Dict, List, Optional

import numpy as np


class RewardComputer:
    """Computes rewards and CVaR for the risk-aware credit allocation problem.

    The reward function balances:
    - Provider revenue (positive contribution)
    - Consumer welfare/costs (negative contribution)
    - Grid stress penalty (negative contribution)

    CVaR is computed at episode end over the distribution of consumer bills.
    """

    def __init__(
        self,
        alpha_revenue: float = 0.3,
        alpha_welfare: float = 0.5,
        alpha_stress: float = 0.2,
        cvar_alpha: float = 0.95,
        reward_scale: float = 0.01,
        num_buildings: int = 5,
        cvar_weight: float = 0.3,
        verbose: int = 0,
    ):
        """Initialize the reward computer.

        Args:
            alpha_revenue: Weight for provider revenue in reward.
            alpha_welfare: Weight for consumer welfare (cost) in reward.
            alpha_stress: Weight for grid stress penalty.
            cvar_alpha: Confidence level for CVaR (e.g., 0.95 = worst 5%).
            reward_scale: Scaling factor for rewards.
            num_buildings: Number of buildings (for per-building normalization).
            cvar_weight: Weight for incremental CVaR penalty in per-step reward.
        """
        # Normalize weights
        total_weight = alpha_revenue + alpha_welfare + alpha_stress
        self.weights = {
            "revenue": alpha_revenue / total_weight,
            "welfare": alpha_welfare / total_weight,
            "stress": alpha_stress / total_weight,
        }
        self.cvar_alpha = cvar_alpha
        self.reward_scale = reward_scale
        self.num_buildings = num_buildings
        self.cvar_weight = cvar_weight
        self.verbose = verbose

        if verbose >= 1 and num_buildings < 20 and cvar_alpha > 0.9:
            import warnings
            warnings.warn(
                f"[DR-Gym] CVaR with {num_buildings} buildings and "
                f"alpha={cvar_alpha} is statistically unreliable. "
                f"Use num_buildings >= 20 for meaningful CVaR estimates.",
                stacklevel=2,
            )

        # Episode tracking
        self.bill_history: List[np.ndarray] = []
        self.reward_history: List[float] = []
        self._episode_revenue: float = 0.0
        self._episode_consumer_cost: float = 0.0
        self._prev_cvar: float = 0.0

    def reset_episode(self) -> None:
        """Clear tracking for a new episode."""
        self.bill_history = []
        self.reward_history = []
        self._episode_revenue = 0.0
        self._episode_consumer_cost = 0.0
        self._prev_cvar = 0.0

    def compute_step_reward(
        self,
        wholesale_price: float,
        credit_issued: float,
        aggregate_demand: float,
        actual_consumption: np.ndarray,
        actual_reductions: np.ndarray,
        grid_stress: float,
        retail_price: float,
    ) -> float:
        """Compute reward for a single timestep.

        Args:
            wholesale_price: Wholesale electricity price ($/kWh).
            credit_issued: Credit offered to consumers ($/kWh).
            aggregate_demand: Total demand after reductions (kWh).
            actual_consumption: Per-customer consumption (kWh).
            actual_reductions: Per-customer demand reductions (kWh).
            grid_stress: Grid stress indicator [0, 1].
            retail_price: Base retail price ($/kWh).

        Returns:
            Step reward value.
        """
        # Revenue: aggregator earns spread between wholesale and retail minus credits
        # Revenue = (retail_price - credit) * demand - wholesale_price * demand
        # Simplified: Revenue = (retail_price - credit - wholesale_price) * demand
        effective_margin = retail_price - credit_issued - wholesale_price
        revenue = effective_margin * aggregate_demand

        # Consumer costs: what consumers pay
        # They pay: (retail_price - credit) * consumption
        effective_price = retail_price - credit_issued
        consumer_costs = effective_price * actual_consumption
        total_consumer_cost = consumer_costs.sum()

        # Store bills for CVaR computation
        self.bill_history.append(consumer_costs.copy())

        # Track episode totals
        self._episode_revenue += revenue
        self._episode_consumer_cost += total_consumer_cost

        # Grid stress penalty (want to minimize stress)
        stress_penalty = grid_stress

        # Per-building normalization so all components are at compatible scale
        normalized_revenue = revenue / self.num_buildings
        normalized_consumer_cost = total_consumer_cost / self.num_buildings

        # Compute weighted reward
        # Revenue is positive contribution
        # Consumer cost is negative (we want to minimize consumer burden)
        # Stress is negative (we want to minimize grid stress)
        reward = (
            self.weights["revenue"] * normalized_revenue
            - self.weights["welfare"] * normalized_consumer_cost
            - self.weights["stress"] * stress_penalty
        )

        # Apply scaling
        reward *= self.reward_scale

        # Incremental CVaR penalty (running risk signal)
        incremental_cvar = self._compute_incremental_cvar()
        reward -= self.cvar_weight * incremental_cvar * self.reward_scale

        self.reward_history.append(reward)
        return reward

    def _compute_incremental_cvar(self) -> float:
        """Compute incremental CVaR change from previous step.

        Computes CVaR of cumulative per-customer bills so far, returns
        the delta from the previous step's CVaR. This provides a running
        risk signal instead of only at episode end.

        Returns:
            Change in CVaR from previous step (normalized per building).
        """
        if len(self.bill_history) < 1:
            return 0.0

        # Stack bill history: shape (num_timesteps, num_customers)
        bills = np.array(self.bill_history)
        # Cumulative per-customer bills so far
        cumulative_bills = bills.sum(axis=0)

        if len(cumulative_bills) == 0:
            return 0.0

        # Compute current CVaR (already per-customer, no building normalization needed)
        var_threshold = np.quantile(cumulative_bills, self.cvar_alpha)
        worst_bills = cumulative_bills[cumulative_bills >= var_threshold]
        current_cvar = float(worst_bills.mean()) if len(worst_bills) > 0 else float(var_threshold)

        # Compute delta
        delta = current_cvar - self._prev_cvar
        self._prev_cvar = current_cvar

        return delta

    def compute_episode_cvar(self) -> float:
        """Compute CVaR of consumer bills at episode end.

        CVaR_α[X] = E[X | X ≥ VaR_α[X]]

        For consumer bills, this is the expected bill for the worst-off
        consumers (those with bills in the top (1-α) quantile).

        Returns:
            CVaR value (average of worst bills).
        """
        if not self.bill_history:
            return 0.0

        # Stack bill history: shape (num_timesteps, num_customers)
        bills = np.array(self.bill_history)

        # Total bill per customer over episode
        total_bills_per_customer = bills.sum(axis=0)

        if len(total_bills_per_customer) == 0:
            return 0.0

        # Compute VaR (alpha-quantile)
        var_threshold = np.quantile(total_bills_per_customer, self.cvar_alpha)

        # CVaR: mean of bills >= threshold
        worst_bills = total_bills_per_customer[total_bills_per_customer >= var_threshold]

        if len(worst_bills) == 0:
            return float(var_threshold)

        cvar = float(worst_bills.mean())
        return cvar

    def compute_var(self, alpha: Optional[float] = None) -> float:
        """Compute Value-at-Risk of consumer bills.

        Args:
            alpha: Confidence level (uses instance default if not specified).

        Returns:
            VaR value (alpha-quantile of bills).
        """
        if not self.bill_history:
            return 0.0

        if alpha is None:
            alpha = self.cvar_alpha

        bills = np.array(self.bill_history)
        total_bills = bills.sum(axis=0)

        return float(np.quantile(total_bills, alpha))

    def get_episode_summary(self) -> Dict[str, float]:
        """Get summary of episode metrics.

        Returns:
            Dictionary with episode summary statistics.
        """
        if not self.bill_history:
            return {
                "total_revenue": 0.0,
                "total_consumer_cost": 0.0,
                "mean_reward": 0.0,
                "total_reward": 0.0,
                "cvar": 0.0,
                "var": 0.0,
                "mean_bill": 0.0,
                "max_bill": 0.0,
            }

        bills = np.array(self.bill_history)
        total_bills = bills.sum(axis=0)

        return {
            "total_revenue": self._episode_revenue,
            "total_consumer_cost": self._episode_consumer_cost,
            "mean_reward": float(np.mean(self.reward_history)),
            "total_reward": float(np.sum(self.reward_history)),
            "cvar": self.compute_episode_cvar(),
            "var": self.compute_var(),
            "mean_bill": float(total_bills.mean()),
            "max_bill": float(total_bills.max()),
        }

    def get_bill_distribution(self) -> np.ndarray:
        """Get the distribution of total bills per customer.

        Returns:
            Array of total bills per customer over the episode.
        """
        if not self.bill_history:
            return np.array([])

        bills = np.array(self.bill_history)
        return bills.sum(axis=0)
