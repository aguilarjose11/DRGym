"""Customer Response Model for demand reduction behavior.

This module models how consumers respond to credit offers,
including acceptance probability and demand reduction amounts.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import numpy as np


class BaseCustomerResponseModel(ABC):
    """Abstract base class for customer response models."""

    @abstractmethod
    def compute_response(
        self,
        credit_offered: float,
        baseline_demand: np.ndarray,
        num_customers: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute customer response to credit offer.

        Args:
            credit_offered: Credit amount offered ($/kWh).
            baseline_demand: Baseline demand per customer (kWh).
            num_customers: Number of customers.

        Returns:
            Tuple of (accepted, reductions):
                - accepted: Boolean array of which customers accepted.
                - reductions: kWh reduction per customer.
        """
        pass


class CustomerResponseModel(BaseCustomerResponseModel):
    """Simple stochastic customer response model.

    Models customer behavior with:
    - Bernoulli acceptance based on fixed probability
    - Gaussian demand reduction (as fraction of baseline)
    - Credit-sensitive acceptance (higher credits = higher acceptance)
    """

    def __init__(
        self,
        acceptance_prob: float = 0.7,
        reduction_mean: float = 0.15,
        reduction_std: float = 0.05,
        credit_sensitivity: float = 2.0,
        verbose: int = 0,
    ):
        """Initialize the customer response model.

        Args:
            acceptance_prob: Base probability of accepting credit offer.
            reduction_mean: Mean fraction of demand reduced if accepting.
            reduction_std: Std dev of demand reduction fraction.
            credit_sensitivity: How much credit amount affects acceptance.
        """
        self.base_acceptance_prob = acceptance_prob
        self.reduction_mean = reduction_mean
        self.reduction_std = reduction_std
        self.credit_sensitivity = credit_sensitivity
        self.verbose = verbose
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        """Reset the random state.

        Args:
            seed: Optional random seed.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def compute_response(
        self,
        credit_offered: float,
        baseline_demand: np.ndarray,
        num_customers: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute customer response to credit offer.

        For each customer:
        1. Determine acceptance based on credit amount
        2. If accepted, sample demand reduction
        3. Clip reduction to valid range [0, baseline]

        Args:
            credit_offered: Credit amount offered ($/kWh).
            baseline_demand: Baseline demand per customer (kWh).
            num_customers: Number of customers.

        Returns:
            Tuple of (accepted, reductions):
                - accepted: Boolean array of which customers accepted.
                - reductions: kWh reduction per customer.
        """
        # Ensure baseline_demand has correct shape
        if len(baseline_demand) < num_customers:
            baseline_demand = np.pad(
                baseline_demand,
                (0, num_customers - len(baseline_demand)),
                constant_values=0,
            )
        baseline_demand = baseline_demand[:num_customers]

        # Compute acceptance probability based on credit amount
        # Higher credit -> higher acceptance probability
        # Using logistic function: P(accept) = base_prob * sigmoid(sensitivity * credit)
        credit_factor = 1 / (1 + np.exp(-self.credit_sensitivity * (credit_offered - 0.05)))
        effective_acceptance_prob = self.base_acceptance_prob * (0.5 + 0.5 * credit_factor)
        effective_acceptance_prob = min(0.95, max(0.1, effective_acceptance_prob))

        # Sample acceptance for each customer
        accepted = self._rng.random(num_customers) < effective_acceptance_prob

        # Sample reduction fractions for those who accepted
        reduction_fractions = self._rng.normal(
            self.reduction_mean,
            self.reduction_std,
            num_customers,
        )

        # Clip reduction fractions to valid range
        reduction_fractions = np.clip(reduction_fractions, 0, 0.5)

        # Compute actual reductions (only for those who accepted)
        reductions = np.where(
            accepted,
            reduction_fractions * baseline_demand,
            0.0,
        )

        # Ensure reductions don't exceed baseline
        reductions = np.clip(reductions, 0, baseline_demand)

        return accepted, reductions

    def get_expected_reduction(
        self,
        credit_offered: float,
        baseline_demand: np.ndarray,
    ) -> float:
        """Get expected total reduction for given credit and demand.

        Args:
            credit_offered: Credit amount offered ($/kWh).
            baseline_demand: Baseline demand per customer (kWh).

        Returns:
            Expected total demand reduction (kWh).
        """
        # Expected acceptance probability
        credit_factor = 1 / (1 + np.exp(-self.credit_sensitivity * (credit_offered - 0.05)))
        expected_acceptance = self.base_acceptance_prob * (0.5 + 0.5 * credit_factor)

        # Expected reduction per accepting customer
        expected_reduction_fraction = self.reduction_mean

        # Total expected reduction
        return expected_acceptance * expected_reduction_fraction * baseline_demand.sum()


class CreditProportionalResponseModel(BaseCustomerResponseModel):
    """Customer response model where reduction is proportional to credit.

    Higher credits lead to both higher acceptance and larger reductions.
    """

    def __init__(
        self,
        max_acceptance_prob: float = 0.9,
        max_reduction_fraction: float = 0.3,
        credit_at_half_max: float = 0.05,
        variability: float = 0.1,
    ):
        """Initialize the credit-proportional response model.

        Args:
            max_acceptance_prob: Maximum acceptance probability.
            max_reduction_fraction: Maximum demand reduction fraction.
            credit_at_half_max: Credit amount at which response is 50% of max.
            variability: Noise level in responses.
        """
        self.max_acceptance_prob = max_acceptance_prob
        self.max_reduction_fraction = max_reduction_fraction
        self.credit_at_half_max = credit_at_half_max
        self.variability = variability
        self._rng = np.random.default_rng()

    def reset(self, seed: int | None = None) -> None:
        """Reset random state."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def compute_response(
        self,
        credit_offered: float,
        baseline_demand: np.ndarray,
        num_customers: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute response with credit-proportional behavior."""
        # Ensure baseline_demand has correct shape
        if len(baseline_demand) < num_customers:
            baseline_demand = np.pad(
                baseline_demand,
                (0, num_customers - len(baseline_demand)),
                constant_values=0,
            )
        baseline_demand = baseline_demand[:num_customers]

        # Response curve: saturating function of credit
        response_level = credit_offered / (credit_offered + self.credit_at_half_max)

        # Acceptance probability
        acceptance_prob = self.max_acceptance_prob * response_level
        accepted = self._rng.random(num_customers) < acceptance_prob

        # Reduction fraction
        base_reduction = self.max_reduction_fraction * response_level
        reduction_fractions = self._rng.normal(
            base_reduction,
            self.variability,
            num_customers,
        )
        reduction_fractions = np.clip(reduction_fractions, 0, self.max_reduction_fraction)

        # Apply reductions only to accepted customers
        reductions = np.where(accepted, reduction_fractions * baseline_demand, 0.0)
        reductions = np.clip(reductions, 0, baseline_demand)

        return accepted, reductions


class HeterogeneousCustomerModel(BaseCustomerResponseModel):
    """Heterogeneous customer model with per-customer types and fatigue.

    Each customer is assigned a type (price_sensitive, eco_conscious, neutral,
    reluctant) with type-specific acceptance and reduction parameters.
    Consecutive activations cause fatigue that reduces acceptance probability.
    """

    # Per-type parameters: (base_accept, reduction_mean, reduction_std, credit_sensitivity)
    TYPE_PARAMS: Dict[str, Tuple[float, float, float, float]] = {
        "price_sensitive": (0.80, 0.20, 0.06, 3.0),
        "eco_conscious": (0.85, 0.18, 0.05, 1.5),
        "neutral": (0.65, 0.12, 0.04, 2.0),
        "reluctant": (0.40, 0.08, 0.03, 1.0),
    }

    DEFAULT_DISTRIBUTION: Dict[str, float] = {
        "price_sensitive": 0.30,
        "eco_conscious": 0.20,
        "neutral": 0.35,
        "reluctant": 0.15,
    }

    def __init__(
        self,
        num_customers: int = 5,
        type_distribution: Optional[Dict[str, float]] = None,
        fatigue_rate: float = 0.1,
        min_fatigue_factor: float = 0.3,
        seed: Optional[int] = None,
        verbose: int = 0,
    ):
        """Initialize heterogeneous customer model.

        Args:
            num_customers: Number of customers to simulate.
            type_distribution: Dict mapping type names to probability weights.
            fatigue_rate: Rate of fatigue per consecutive activation.
            min_fatigue_factor: Minimum fatigue factor (floor).
            seed: Optional random seed.
            verbose: Verbosity level.
        """
        self.num_customers = num_customers
        self.type_distribution = type_distribution or self.DEFAULT_DISTRIBUTION
        self.fatigue_rate = fatigue_rate
        self.min_fatigue_factor = min_fatigue_factor
        self.verbose = verbose
        self._rng = np.random.default_rng(seed)

        # Assign types to customers
        self._customer_types: list[str] = []
        self._base_accept = np.zeros(num_customers)
        self._reduction_mean = np.zeros(num_customers)
        self._reduction_std = np.zeros(num_customers)
        self._credit_sensitivity = np.zeros(num_customers)
        self._consecutive_activations = np.zeros(num_customers)

        self._assign_types()

    def _assign_types(self) -> None:
        """Assign types to customers based on distribution."""
        type_names = list(self.type_distribution.keys())
        type_probs = np.array([self.type_distribution[t] for t in type_names])
        type_probs = type_probs / type_probs.sum()  # Normalize

        type_indices = self._rng.choice(
            len(type_names), size=self.num_customers, p=type_probs
        )

        self._customer_types = [type_names[i] for i in type_indices]
        for i, type_name in enumerate(self._customer_types):
            params = self.TYPE_PARAMS[type_name]
            self._base_accept[i] = params[0]
            self._reduction_mean[i] = params[1]
            self._reduction_std[i] = params[2]
            self._credit_sensitivity[i] = params[3]

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset fatigue state and optionally reseed.

        Args:
            seed: Optional random seed.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._assign_types()
        self._consecutive_activations = np.zeros(self.num_customers)

    def compute_response(
        self,
        credit_offered: float,
        baseline_demand: np.ndarray,
        num_customers: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute per-customer heterogeneous response with fatigue.

        Args:
            credit_offered: Credit amount offered ($/kWh).
            baseline_demand: Baseline demand per customer (kWh).
            num_customers: Number of customers.

        Returns:
            Tuple of (accepted, reductions).
        """
        # Ensure baseline_demand has correct shape
        if len(baseline_demand) < num_customers:
            baseline_demand = np.pad(
                baseline_demand,
                (0, num_customers - len(baseline_demand)),
                constant_values=0,
            )
        baseline_demand = baseline_demand[:num_customers]

        # Per-customer fatigue factor
        fatigue = np.maximum(
            self.min_fatigue_factor,
            1.0 - self.fatigue_rate * self._consecutive_activations[:num_customers],
        )

        # Per-customer credit response (logistic, per-type sensitivity)
        credit_factor = 1.0 / (
            1.0 + np.exp(
                -self._credit_sensitivity[:num_customers]
                * (credit_offered - 0.05)
            )
        )

        # Effective acceptance probability
        effective_accept = (
            self._base_accept[:num_customers]
            * fatigue
            * (0.5 + 0.5 * credit_factor)
        )
        effective_accept = np.clip(effective_accept, 0.05, 0.95)

        # Sample acceptance per customer
        accepted = self._rng.random(num_customers) < effective_accept

        # Update consecutive activations
        self._consecutive_activations[:num_customers] = np.where(
            accepted,
            self._consecutive_activations[:num_customers] + 1,
            0,
        )

        # Sample reduction per customer (per-type mean/std)
        reduction_fractions = self._rng.normal(
            self._reduction_mean[:num_customers],
            self._reduction_std[:num_customers],
        )
        reduction_fractions = np.clip(reduction_fractions, 0, 0.5)

        # Apply reductions only to accepted customers
        reductions = np.where(accepted, reduction_fractions * baseline_demand, 0.0)
        reductions = np.clip(reductions, 0, baseline_demand)

        return accepted, reductions

    def get_customer_types(self) -> list[str]:
        """Return the list of assigned customer types."""
        return self._customer_types.copy()
