"""Tests for baseline policies."""

import numpy as np
import pytest

import sys
sys.path.insert(0, 'src')

from risk_aware_grid.baselines.no_credit import NoCreditPolicy
from risk_aware_grid.baselines.uniform_credit import UniformCreditPolicy
from risk_aware_grid.baselines.rule_based import (
    RuleBasedPolicy,
    BudgetAwareRulePolicy,
    ForecastAwareBudgetPolicy,
)
from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config


@pytest.fixture
def env():
    """Create environment for testing baselines."""
    config = get_default_config()
    config["num_buildings"] = 5
    config["random_start"] = False
    config["verbose"] = 0
    return DemandResponseEnv(config=config)


class TestNoCreditPolicy:
    """Tests for NoCreditPolicy."""

    def test_action_is_zero(self):
        """Test action is always zero."""
        policy = NoCreditPolicy()
        obs = np.random.randn(32)
        action = policy.select_action(obs)
        assert action[0] == 0.0

    def test_action_shape(self):
        """Test action has correct shape."""
        policy = NoCreditPolicy()
        obs = np.random.randn(32)
        action = policy.select_action(obs)
        assert action.shape == (1,)

    def test_can_run_episode(self, env):
        """Test policy can complete an episode."""
        policy = NoCreditPolicy()
        obs, _ = env.reset(seed=42)

        total_reward = 0.0
        for _ in range(24):
            action = policy.select_action(obs)
            obs, reward, terminated, _, _ = env.step(action)
            total_reward += reward
            if terminated:
                break

        assert terminated


class TestUniformCreditPolicy:
    """Tests for UniformCreditPolicy."""

    def test_action_is_constant(self):
        """Test action is constant value."""
        policy = UniformCreditPolicy(credit_amount=0.05)
        obs1 = np.random.randn(32)
        obs2 = np.random.randn(32)

        action1 = policy.select_action(obs1)
        action2 = policy.select_action(obs2)

        assert action1[0] == pytest.approx(0.05, rel=1e-5)
        assert action2[0] == pytest.approx(0.05, rel=1e-5)

    def test_different_amounts(self):
        """Test different credit amounts."""
        policy_low = UniformCreditPolicy(credit_amount=0.02)
        policy_high = UniformCreditPolicy(credit_amount=0.08)

        obs = np.random.randn(32)

        assert policy_low.select_action(obs)[0] == pytest.approx(0.02, rel=1e-5)
        assert policy_high.select_action(obs)[0] == pytest.approx(0.08, rel=1e-5)

    def test_can_run_episode(self, env):
        """Test policy can complete an episode."""
        policy = UniformCreditPolicy(credit_amount=0.05)
        obs, _ = env.reset(seed=42)

        for _ in range(24):
            action = policy.select_action(obs)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                break

        assert terminated


class TestRuleBasedPolicy:
    """Tests for RuleBasedPolicy."""

    def test_high_price_high_credit(self):
        """Test high credit when price is high."""
        policy = RuleBasedPolicy(high_price_threshold=0.20)

        # Create observation with high price
        obs = np.zeros(32)
        obs[3] = 0.25  # Wholesale price above threshold
        obs[12] = 0.3  # Low grid stress

        action = policy.select_action(obs)
        assert action[0] == pytest.approx(0.10, rel=1e-5)  # High credit

    def test_high_stress_high_credit(self):
        """Test high credit when stress is high."""
        policy = RuleBasedPolicy(high_stress_threshold=0.7)

        obs = np.zeros(32)
        obs[3] = 0.10  # Low price
        obs[12] = 0.8  # High grid stress

        action = policy.select_action(obs)
        assert action[0] == pytest.approx(0.10, rel=1e-5)  # High credit

    def test_low_conditions_low_credit(self):
        """Test low credit when conditions are normal."""
        policy = RuleBasedPolicy()

        obs = np.zeros(32)
        obs[3] = 0.10  # Low price
        obs[12] = 0.3  # Low stress

        action = policy.select_action(obs)
        assert action[0] == pytest.approx(0.02, rel=1e-5)  # Low credit

    def test_can_run_episode(self, env):
        """Test policy can complete an episode."""
        policy = RuleBasedPolicy()
        obs, _ = env.reset(seed=42)

        for _ in range(24):
            action = policy.select_action(obs)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                break

        assert terminated


class TestBudgetAwareRulePolicy:
    """Tests for BudgetAwareRulePolicy."""

    def test_reduces_credit_when_budget_low(self):
        """Test credit is reduced when budget is low."""
        policy = BudgetAwareRulePolicy(budget_conserve_threshold=0.3)

        # High budget observation
        obs_high = np.zeros(32)
        obs_high[3] = 0.25  # High price
        obs_high[13] = 100.0  # High budget

        # Low budget observation
        obs_low = np.zeros(32)
        obs_low[3] = 0.25  # High price
        obs_low[13] = 10.0  # Low budget

        # First call sets initial budget
        action_high = policy.select_action(obs_high)
        policy.reset()

        # Second policy for low budget
        policy2 = BudgetAwareRulePolicy(budget_conserve_threshold=0.3)
        policy2._initial_budget = 100.0  # Set initial budget
        action_low = policy2.select_action(obs_low)

        # Low budget should result in lower credit
        assert action_low[0] < action_high[0]


class TestForecastAwareBudgetPolicy:
    """Tests for ForecastAwareBudgetPolicy."""

    def test_high_credit_when_forecast_stressed(self):
        """Issues high credit when forecast maximum exceeds the threshold."""
        policy = ForecastAwareBudgetPolicy(stress_percentile=0.75)

        obs = np.zeros(32)
        obs[3] = 0.05   # low current price
        obs[4:8] = [0.05, 0.05, 0.05, 0.05]  # seed history at low price
        obs[13] = 100.0  # full budget

        # Warm up history with low prices so threshold is low
        for _ in range(10):
            policy.select_action(obs)

        # Now present a forecast spike that exceeds the rolling threshold
        obs_stressed = obs.copy()
        obs_stressed[4:8] = [0.40, 0.50, 0.45, 0.35]  # high forecast
        action = policy.select_action(obs_stressed)
        assert action[0] > 0.05  # should exceed base_credit

    def test_base_credit_when_unstressed(self):
        """Issues only base_credit when forecast shows no stress."""
        policy = ForecastAwareBudgetPolicy(base_credit=0.02)

        obs = np.zeros(32)
        obs[3] = 0.30   # seed history at high prices
        obs[4:8] = [0.30, 0.30, 0.30, 0.30]
        obs[13] = 100.0

        # Warm up with high prices so threshold is high
        for _ in range(20):
            policy.select_action(obs)

        # Present a low forecast — below the now-high threshold
        obs_calm = obs.copy()
        obs_calm[4:8] = [0.05, 0.05, 0.05, 0.05]
        action = policy.select_action(obs_calm)
        assert action[0] == pytest.approx(0.02, rel=1e-5)

    def test_scales_down_near_reserve(self):
        """Credit scales down as budget approaches the reserve floor."""
        policy = ForecastAwareBudgetPolicy(
            budget_reserve_fraction=0.2,
            high_credit=0.10,
        )
        # Pre-warm history with low prices so threshold is low, then force
        # stressed mode by presenting a forecast well above that threshold.
        warm_obs = np.zeros(32)
        warm_obs[3] = 0.05
        warm_obs[4:8] = [0.05, 0.05, 0.05, 0.05]
        warm_obs[13] = 100.0
        for _ in range(20):
            policy.select_action(warm_obs)

        # Full budget, high forecast → full high_credit expected
        obs_full = warm_obs.copy()
        obs_full[4:8] = [0.50, 0.50, 0.50, 0.50]  # clearly above low threshold
        obs_full[13] = 100.0
        action_full = policy.select_action(obs_full)

        # Low budget (just above reserve), same stress → scaled-down credit
        obs_low = obs_full.copy()
        obs_low[13] = 25.0   # 25% remaining — just above 20% reserve
        action_low = policy.select_action(obs_low)

        assert action_low[0] < action_full[0]

    def test_reset_clears_state(self):
        """Reset clears price history and initial budget."""
        policy = ForecastAwareBudgetPolicy()
        obs = np.zeros(32)
        obs[3] = 0.10
        obs[13] = 50.0
        policy.select_action(obs)
        assert len(policy._price_history) > 0
        assert policy._initial_budget > 0

        policy.reset()
        assert len(policy._price_history) == 0
        assert policy._initial_budget == 0.0

    def test_can_run_full_episode(self, env):
        """Policy completes a full episode without errors."""
        policy = ForecastAwareBudgetPolicy()
        obs, _ = env.reset(seed=42)

        for _ in range(24):
            action = policy.select_action(obs)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                break

        assert terminated


class TestBaselineComparison:
    """Tests comparing baseline policies."""

    def test_no_credit_baseline(self, env):
        """Test no credit policy produces valid results."""
        policy = NoCreditPolicy()
        obs, _ = env.reset(seed=42)

        total_reward = 0.0
        for _ in range(24):
            action = policy.select_action(obs)
            obs, reward, terminated, _, info = env.step(action)
            total_reward += reward

        assert "episode_cvar" in info

    def test_policies_differ(self, env):
        """Test different policies produce different results."""
        policies = [
            NoCreditPolicy(),
            UniformCreditPolicy(credit_amount=0.05),
            RuleBasedPolicy(),
        ]

        results = []
        for policy in policies:
            obs, _ = env.reset(seed=42)
            total_credits = 0.0

            for _ in range(24):
                action = policy.select_action(obs)
                total_credits += action[0]
                obs, _, terminated, _, _ = env.step(action)

            results.append(total_credits)

        # No credit should have zero total
        assert results[0] == 0.0
        # Others should have positive totals
        assert results[1] > 0
        assert results[2] > 0
        # They shouldn't all be the same
        assert not (results[1] == results[2])
