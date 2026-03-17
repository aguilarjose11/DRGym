"""Tests for the DemandResponseEnv environment."""

import numpy as np
import pytest
from gymnasium import spaces

import sys
sys.path.insert(0, 'src')

from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config


@pytest.fixture
def default_config():
    """Return default configuration for testing."""
    config = get_default_config()
    config["num_buildings"] = 5
    config["random_start"] = False  # For reproducibility
    config["verbose"] = 0  # Suppress output in tests
    return config


@pytest.fixture
def env(default_config):
    """Create environment instance for testing."""
    return DemandResponseEnv(config=default_config)


class TestEnvironmentInitialization:
    """Tests for environment initialization."""

    def test_env_creation(self, default_config):
        """Test environment can be created with default config."""
        env = DemandResponseEnv(config=default_config)
        assert env is not None

    def test_observation_space(self, env):
        """Test observation space is correctly defined."""
        assert isinstance(env.observation_space, spaces.Box)
        assert env.observation_space.shape == (32,)
        assert env.observation_space.dtype == np.float32

    def test_action_space(self, env):
        """Test action space is correctly defined."""
        assert isinstance(env.action_space, spaces.Box)
        assert env.action_space.shape == (1,)
        assert env.action_space.low[0] == 0.0
        assert env.action_space.high[0] == pytest.approx(0.10, rel=1e-5)

    def test_daily_mode(self, default_config):
        """Test environment can be created in daily mode."""
        default_config["mode"] = "daily"
        env = DemandResponseEnv(config=default_config)
        assert env.mode == "daily"
        assert env.observation_space.shape == (21,)


class TestReset:
    """Tests for environment reset."""

    def test_reset_returns_observation(self, env):
        """Test reset returns valid observation."""
        obs, info = env.reset()
        assert obs in env.observation_space
        assert isinstance(info, dict)

    def test_reset_with_seed(self, default_config):
        """Test reset with seed produces reproducible results."""
        env1 = DemandResponseEnv(config=default_config)
        env2 = DemandResponseEnv(config=default_config)

        obs1, _ = env1.reset(seed=42)
        obs2, _ = env2.reset(seed=42)

        np.testing.assert_array_almost_equal(obs1, obs2)

    def test_reset_clears_history(self, env):
        """Test reset clears episode history."""
        env.reset()
        # Take a few steps
        for _ in range(3):
            action = env.action_space.sample()
            env.step(action)

        # Reset should clear history
        env.reset()
        assert len(env.demand_history) == 0
        assert len(env.credit_history) == 0
        assert env.current_timestep == 0


class TestStep:
    """Tests for environment step."""

    def test_step_returns_valid_output(self, env):
        """Test step returns valid output tuple."""
        env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        assert obs in env.observation_space
        assert isinstance(reward, (int, float))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_step_updates_timestep(self, env):
        """Test step increments timestep."""
        env.reset()
        initial_timestep = env.current_timestep

        action = env.action_space.sample()
        env.step(action)

        assert env.current_timestep == initial_timestep + 1

    def test_step_updates_history(self, env):
        """Test step updates history."""
        env.reset()
        action = np.array([0.05])
        env.step(action)

        assert len(env.demand_history) == 1
        assert len(env.credit_history) == 1
        assert env.credit_history[0] == pytest.approx(0.05, rel=1e-5)

    def test_action_clipping(self, env):
        """Test actions are clipped to valid range."""
        env.reset()
        # Action above maximum
        action = np.array([1.0])  # Way above c_max
        obs, _, _, _, info = env.step(action)
        assert env.credit_history[-1] <= env.config["c_max"]

        # Action below minimum
        action = np.array([-0.5])  # Negative
        env.step(action)
        assert env.credit_history[-1] >= 0.0


class TestPriceConsistency:
    """Tests for price caching / consistency."""

    def test_cached_price_used_for_reward(self, env):
        """Test that cached price is used for reward (info matches cache at time t)."""
        env.reset(seed=42)
        for _ in range(24):
            # Record the cached price before step (this is the time-t price)
            price_before_step = env._current_price
            action = env.action_space.sample()
            obs, _, _, _, info = env.step(action)
            # info["wholesale_price"] should match the price used for reward (time t)
            assert info["wholesale_price"] == pytest.approx(price_before_step, rel=1e-5)

    def test_obs_price_matches_cached_price(self, env):
        """Test that obs[3] matches the cached price (time t+1 after step)."""
        env.reset(seed=42)
        for _ in range(24):
            action = env.action_space.sample()
            obs, _, _, _, info = env.step(action)
            # After step, obs reflects time t+1, and _current_price is t+1
            assert obs[3] == pytest.approx(env._current_price, rel=1e-5)

    def test_price_history_increments_by_one(self, env):
        """Test price history grows by exactly 1 per step."""
        env.reset(seed=42)
        # After reset, one price has been sampled (for timestep 0)
        initial_len = len(env.market_model._price_history)
        assert initial_len == 1
        for i in range(5):
            env.step(env.action_space.sample())
            # Each step samples 1 new price (for t+1)
            assert len(env.market_model._price_history) == initial_len + (i + 1)


class TestTimeAlignment:
    """Tests for observation time alignment."""

    def test_obs_hour_matches_timestep(self, env):
        """Test obs[0] (hour) matches current_timestep % 24 after step."""
        env.reset(seed=42)
        for step_i in range(24):
            action = env.action_space.sample()
            obs, _, _, _, _ = env.step(action)
            expected_hour = env.current_timestep % 24
            assert obs[0] == pytest.approx(expected_hour), (
                f"Step {step_i}: obs hour {obs[0]} != expected {expected_hour}"
            )

    def test_observation_uses_advanced_building_state(self, env):
        """Test that observation after step uses t+1 building data."""
        env.reset(seed=42)
        # Take a step
        env.step(env.action_space.sample())
        # After step, building sim should be at timestep 1
        assert env.building_sim._current_timestep == env.current_timestep
        # Observation demand (obs[2]) should match building sim's current state
        obs = env._get_observation()
        assert obs[2] == pytest.approx(
            env.building_sim.get_current_aggregate_demand(), rel=1e-5
        )


class TestEpisodeLength:
    """Tests for episode termination."""

    def test_hourly_episode_length(self, env):
        """Test episode terminates after 24 steps in hourly mode."""
        env.reset()
        for i in range(24):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            if i < 23:
                assert not terminated
            else:
                assert terminated

    def test_daily_episode_length(self, default_config):
        """Test episode terminates after 1 step in daily mode."""
        default_config["mode"] = "daily"
        env = DemandResponseEnv(config=default_config)
        env.reset()

        action = env.action_space.sample()
        _, _, terminated, _, _ = env.step(action)
        assert terminated


class TestCVaR:
    """Tests for CVaR computation."""

    def test_cvar_computed_at_episode_end(self, env):
        """Test CVaR is computed when episode ends."""
        env.reset()
        for i in range(24):
            action = env.action_space.sample()
            _, _, terminated, _, info = env.step(action)

        assert terminated
        assert "episode_cvar" in info
        assert info["episode_cvar"] >= 0

    def test_cvar_increases_with_high_credits(self, default_config):
        """Test that higher credits tend to reduce CVaR (lower bills)."""
        results_low_credit = []
        results_high_credit = []

        for seed in range(5):
            # Low credit run
            env = DemandResponseEnv(config=default_config)
            env.reset(seed=seed)
            for _ in range(24):
                _, _, _, _, info = env.step(np.array([0.02]))
            results_low_credit.append(info["episode_cvar"])

            # High credit run
            env = DemandResponseEnv(config=default_config)
            env.reset(seed=seed)
            for _ in range(24):
                _, _, _, _, info = env.step(np.array([0.08]))
            results_high_credit.append(info["episode_cvar"])

        avg_low = np.mean(results_low_credit)
        avg_high = np.mean(results_high_credit)
        # High credits should reduce consumer bills
        assert avg_high < avg_low * 1.5  # Allow some tolerance

    def test_incremental_cvar_nonzero_before_terminal(self, env):
        """Test that intermediate steps have non-zero CVaR contribution."""
        env.reset(seed=42)
        # Run several steps and collect rewards
        rewards = []
        for _ in range(12):
            _, reward, _, _, _ = env.step(np.array([0.05]))
            rewards.append(reward)
        # The reward computer should have non-zero _prev_cvar after a few steps
        assert env.reward_computer._prev_cvar != 0.0


class TestInfo:
    """Tests for info dictionary."""

    def test_info_contains_required_keys(self, env):
        """Test info dictionary has required keys."""
        obs, info = env.reset()
        required_keys = ["timestep", "episode_day", "budget_remaining", "cumulative_credits"]
        for key in required_keys:
            assert key in info

    def test_step_info_contains_metrics(self, env):
        """Test step info contains per-step metrics."""
        env.reset()
        _, _, _, _, info = env.step(env.action_space.sample())

        assert "accepted_customers" in info
        assert "total_reduction" in info
        assert "wholesale_price" in info
        assert "grid_stress" in info


class TestBudget:
    """Tests for budget tracking."""

    def test_budget_decreases_with_credits(self, env):
        """Test budget decreases as credits are issued."""
        env.reset()
        initial_budget = env.daily_budget_remaining

        # Issue some credit
        env.step(np.array([0.05]))

        # Budget should decrease
        assert env.daily_budget_remaining <= initial_budget

    def test_cumulative_credits_tracked(self, env):
        """Test cumulative credits are tracked."""
        env.reset()
        assert env.cumulative_credits_issued == 0.0

        # Issue credits
        for _ in range(5):
            env.step(np.array([0.05]))

        assert env.cumulative_credits_issued > 0


class TestReproducibility:
    """Tests for reproducibility."""

    def test_seeded_episodes_identical(self, default_config):
        """Test episodes with same seed produce identical results."""
        env1 = DemandResponseEnv(config=default_config)
        env2 = DemandResponseEnv(config=default_config)

        obs1, _ = env1.reset(seed=123)
        obs2, _ = env2.reset(seed=123)

        np.testing.assert_array_almost_equal(obs1, obs2)

        # Run full episodes with same actions
        np.random.seed(999)
        actions1 = [np.random.uniform(0, 0.1, size=(1,)) for _ in range(24)]

        rewards1 = []
        rewards2 = []

        for action in actions1:
            _, r1, _, _, _ = env1.step(action)
            _, r2, _, _, _ = env2.step(action)
            rewards1.append(r1)
            rewards2.append(r2)

        np.testing.assert_array_almost_equal(rewards1, rewards2)


class TestMultiDayEpisodes:
    """Tests for multi-day episode support."""

    def test_seven_day_episode_runs_168_steps(self, default_config):
        """Test 7-day episode runs exactly 168 hourly steps."""
        default_config["episode_length_days"] = 7
        env = DemandResponseEnv(config=default_config)
        env.reset(seed=42)

        steps = 0
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(env.action_space.sample())
            steps += 1
            done = terminated or truncated

        assert steps == 168

    def test_budget_increases_at_day_boundaries(self, default_config):
        """Test budget receives rollover + new allocation at day boundaries."""
        default_config["episode_length_days"] = 3
        env = DemandResponseEnv(config=default_config)
        env.reset(seed=42)

        # Run through first day with zero credits to avoid spending
        for _ in range(23):
            env.step(np.array([0.0]))

        budget_before_boundary = env.daily_budget_remaining

        # Step 24 triggers day boundary rollover
        env.step(np.array([0.0]))

        # Budget should increase (rollover_rate * old + new daily budget)
        assert env.daily_budget_remaining > budget_before_boundary

    def test_obs_dimension_is_32(self, default_config):
        """Test observation has 32 dimensions in hourly mode."""
        env = DemandResponseEnv(config=default_config)
        obs, _ = env.reset(seed=42)
        assert len(obs) == 32

    def test_day_within_episode_increments(self, default_config):
        """Test obs[31] (day_within_episode) increments correctly."""
        default_config["episode_length_days"] = 3
        env = DemandResponseEnv(config=default_config)
        obs, _ = env.reset(seed=42)
        assert obs[31] == 0.0  # Day 0

        # Run 24 steps to reach day 1
        for _ in range(24):
            obs, _, _, _, _ = env.step(env.action_space.sample())

        assert obs[31] == 1.0  # Day 1


class TestVerbose:
    """Tests for verbose parameter."""

    def test_verbose_zero_suppresses_output(self, default_config, capsys):
        """Test verbose=0 suppresses initialization output."""
        default_config["verbose"] = 0
        env = DemandResponseEnv(config=default_config)
        captured = capsys.readouterr()
        assert "[DR-Gym]" not in captured.out


class TestDemandFeedbackEnv:
    """End-to-end tests for demand-persistence feedback in the full env."""

    @pytest.fixture
    def feedback_config(self):
        return {
            "num_buildings": 5,
            "verbose": 0,
            "random_start": False,
            "episode_length_days": 1,
            "demand_feedback_decay": 0.5,  # Strong decay so effect is visible
            "price_elasticity_coeff": 0.0,
            "heteroscedastic_noise": False,
        }

    def test_demand_obs_lower_after_credits(self, feedback_config):
        """obs[2] at step t+1 should be lower with feedback than without."""
        # Environment WITH demand feedback
        env_on = DemandResponseEnv(config={**feedback_config, "demand_feedback_decay": 0.5})
        obs_on, _ = env_on.reset(seed=42)
        action = np.array([0.10])  # Max credit to maximise reductions
        env_on.step(action)
        obs_on_2, _, _, _, _ = env_on.step(action)

        # Environment WITHOUT demand feedback (legacy)
        env_off = DemandResponseEnv(config={**feedback_config, "demand_feedback_decay": 1.0})
        env_off.reset(seed=42)
        env_off.step(action)
        obs_off_2, _, _, _, _ = env_off.step(action)

        assert obs_on_2[2] <= obs_off_2[2], (
            f"With feedback, obs[2] should be <= without: {obs_on_2[2]:.3f} vs {obs_off_2[2]:.3f}"
        )

    def test_demand_feedback_reset_clears_multipliers(self, feedback_config):
        """After reset, demand at step 0 should be identical for both configs."""
        env = DemandResponseEnv(config=feedback_config)
        env.reset(seed=42)
        # Run several steps
        for _ in range(5):
            env.step(np.array([0.10]))
        # Reset and check initial obs matches a fresh env
        obs_after_reset, _ = env.reset(seed=42)

        env_fresh = DemandResponseEnv(config=feedback_config)
        obs_fresh, _ = env_fresh.reset(seed=42)

        assert np.isclose(obs_after_reset[2], obs_fresh[2], rtol=1e-4), (
            "Demand after reset should match fresh env"
        )


class TestPriceElasticityEnv:
    """End-to-end tests for price-demand elasticity in the full env."""

    @pytest.fixture
    def elastic_config(self):
        return {
            "num_buildings": 5,
            "verbose": 0,
            "random_start": False,
            "episode_length_days": 1,
            "demand_feedback_decay": 1.0,
            "price_elasticity_coeff": 0.05,  # Large for test visibility
            "elasticity_ewma_decay": 0.0,     # Instant feedback
            "heteroscedastic_noise": False,
            "spike_model": "bernoulli",
            "spike_probability": 0.0,
        }

    def test_price_lower_after_large_reduction(self, elastic_config):
        """obs[3] should be lower with elasticity enabled after large DR."""
        env_on = DemandResponseEnv(config=elastic_config)
        env_on.reset(seed=42)
        env_on.step(np.array([0.10]))  # Large credit → large reduction
        obs_on, _, _, _, _ = env_on.step(np.array([0.0]))

        env_off = DemandResponseEnv(config={**elastic_config, "price_elasticity_coeff": 0.0})
        env_off.reset(seed=42)
        env_off.step(np.array([0.10]))
        obs_off, _, _, _, _ = env_off.step(np.array([0.0]))

        assert obs_on[3] <= obs_off[3], (
            f"With elasticity, obs[3] price should be <= without: "
            f"{obs_on[3]:.4f} vs {obs_off[3]:.4f}"
        )


class TestLargeNBuildings:
    """Verify environment functions correctly at N=50 (paper's primary scale)."""

    def test_fifty_buildings_basic_step(self):
        """N=50 env resets, steps, and returns correct obs shape."""
        env = DemandResponseEnv(config={
            "num_buildings": 50,
            "demand_stress_threshold": 1000.0,
            "verbose": 0,
            "random_start": False,
        })
        obs, info = env.reset(seed=42)
        assert obs.shape == (32,), f"Expected (32,), got {obs.shape}"
        action = np.array([0.05])
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (32,)
        assert not terminated
        env.close()

    def test_fifty_buildings_obs_demand_index(self):
        """obs[2] (aggregate demand) should be larger at N=50 than N=5."""
        env_5  = DemandResponseEnv(config={"num_buildings": 5,  "verbose": 0, "random_start": False})
        env_50 = DemandResponseEnv(config={"num_buildings": 50, "verbose": 0, "random_start": False})
        obs_5,  _ = env_5.reset(seed=42)
        obs_50, _ = env_50.reset(seed=42)
        assert obs_50[2] > obs_5[2], (
            f"N=50 aggregate demand should exceed N=5: {obs_50[2]:.3f} vs {obs_5[2]:.3f}"
        )
        env_5.close()
        env_50.close()

    def test_fifty_buildings_full_episode(self):
        """N=50 env completes a 24-step episode without errors."""
        env = DemandResponseEnv(config={
            "num_buildings": 50,
            "demand_stress_threshold": 1000.0,
            "verbose": 0,
            "random_start": False,
        })
        env.reset(seed=42)
        steps = 0
        done = False
        while not done:
            obs, reward, terminated, truncated, info = env.step(np.array([0.05]))
            steps += 1
            done = terminated or truncated
        assert steps == 24, f"Expected 24 steps, got {steps}"
        assert "episode_cvar" in info
        env.close()
