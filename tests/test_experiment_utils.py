"""Tests for experiment utilities module."""

import numpy as np
import pytest

import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'notebooks')

from experiment_utils import (
    bootstrap_ci,
    cohens_d,
    evaluate_policy,
    gini_coefficient,
    lorenz_curve,
    make_env,
    percentile_ratio,
    welch_t_test,
)
from risk_aware_grid.utils.config import get_default_config


class TestEnvironmentCreation:
    """Tests for environment creation utilities."""

    def test_make_env(self):
        """Test make_env creates a working environment."""
        env = make_env(config_overrides={"num_buildings": 3, "random_start": False})
        obs, _ = env.reset(seed=42)
        assert obs is not None
        assert len(obs) == 32

    def test_make_env_with_seed(self):
        """Test make_env with seed produces reproducible envs."""
        env1 = make_env(seed=42, config_overrides={"random_start": False})
        env2 = make_env(seed=42, config_overrides={"random_start": False})
        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)
        np.testing.assert_array_almost_equal(obs1, obs2)


class TestEvaluation:
    """Tests for evaluation utilities."""

    def test_evaluate_policy_random(self):
        """Test evaluate_policy with a random policy."""
        env = make_env(config_overrides={"num_buildings": 3, "random_start": False})
        # Random policy
        results = evaluate_policy(
            env,
            policy=lambda obs: env.action_space.sample(),
            n_episodes=3,
            seed=42,
        )
        assert "mean_reward" in results
        assert "mean_cvar" in results
        assert len(results["rewards"]) == 3
        assert len(results["cvars"]) == 3


class TestStatistics:
    """Tests for statistical functions."""

    def test_welch_t_test_different_means(self):
        """Test Welch's t-test detects different means."""
        rng = np.random.default_rng(42)
        a = rng.normal(10, 1, 100)
        b = rng.normal(12, 1, 100)
        result = welch_t_test(a, b)
        assert result["p_value"] < 0.01
        assert result["t_statistic"] < 0  # a < b

    def test_welch_t_test_same_distribution(self):
        """Test Welch's t-test with same distribution."""
        rng = np.random.default_rng(42)
        a = rng.normal(10, 1, 100)
        b = rng.normal(10, 1, 100)
        result = welch_t_test(a, b)
        # p-value should be high (not significant)
        assert result["p_value"] > 0.01

    def test_bootstrap_ci_coverage(self):
        """Test bootstrap CI contains the true mean."""
        rng = np.random.default_rng(42)
        data = rng.normal(5.0, 1.0, 200)
        point, lower, upper = bootstrap_ci(data, alpha=0.05, seed=42)
        assert lower < 5.0 < upper  # True mean should be in CI
        assert point == pytest.approx(np.mean(data))

    def test_cohens_d_known(self):
        """Test Cohen's d with known difference."""
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        b = np.array([6.0, 7.0, 8.0, 9.0, 10.0])
        d = cohens_d(a, b)
        # Large negative effect (a << b)
        assert d < -2.0

    def test_cohens_d_equal(self):
        """Test Cohen's d is zero for equal distributions."""
        a = np.array([1.0, 2.0, 3.0])
        d = cohens_d(a, a)
        assert d == 0.0


class TestEquityMetrics:
    """Tests for equity metrics."""

    def test_gini_equal(self):
        """Test Gini = 0 for perfectly equal distribution."""
        values = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
        assert gini_coefficient(values) == pytest.approx(0.0, abs=1e-10)

    def test_gini_unequal(self):
        """Test Gini > 0 for unequal distribution."""
        values = np.array([1.0, 1.0, 1.0, 1.0, 100.0])
        g = gini_coefficient(values)
        assert 0.0 < g < 1.0

    def test_gini_maximum(self):
        """Test Gini approaches 1 for extreme inequality."""
        values = np.array([0.0, 0.0, 0.0, 0.0, 100.0])
        g = gini_coefficient(values)
        assert g > 0.7

    def test_lorenz_curve_endpoints(self):
        """Test Lorenz curve starts at (0,0) and ends at (1,1)."""
        values = np.array([5.0, 10.0, 15.0, 20.0])
        cum_pop, cum_val = lorenz_curve(values)
        assert cum_pop[0] == 0.0
        assert cum_val[0] == 0.0
        assert cum_pop[-1] == pytest.approx(1.0)
        assert cum_val[-1] == pytest.approx(1.0)

    def test_percentile_ratio_equal(self):
        """Test percentile ratio = 1 for equal values."""
        values = np.array([5.0] * 100)
        assert percentile_ratio(values) == pytest.approx(1.0)

    def test_percentile_ratio_unequal(self):
        """Test percentile ratio > 1 for unequal values."""
        values = np.arange(1, 101, dtype=float)
        ratio = percentile_ratio(values, high=90, low=10)
        assert ratio > 1.0
