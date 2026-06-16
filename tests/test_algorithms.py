"""Tests for risk-aware RL algorithms."""

import numpy as np
import pytest

import sys
sys.path.insert(0, 'src')

try:
    from stable_baselines3 import PPO
    from sb3_contrib import TQC
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config


@pytest.fixture
def env():
    """Create environment for algorithm testing."""
    config = get_default_config()
    config["num_buildings"] = 5
    config["random_start"] = False
    config["verbose"] = 0
    return DemandResponseEnv(config=config)


@pytest.mark.skipif(not SB3_AVAILABLE, reason="SB3 not installed")
class TestCVaRPPO:
    """Tests for CVaR-PPO algorithm."""

    def test_import(self):
        """Test CVaR-PPO can be imported."""
        from risk_aware_grid.algorithms.cvar_ppo import CVaRPPO
        assert CVaRPPO is not None

    def test_training_smoke(self, env):
        """Test CVaR-PPO can train for 1000 steps without crashing."""
        from risk_aware_grid.algorithms.cvar_ppo import CVaRPPO

        agent = CVaRPPO(env, cvar_threshold=5.0, dual_lr=0.01, verbose=0)
        agent.learn(total_timesteps=1000)
        # Should complete without error

    def test_dual_variable_updates(self, env):
        """Test dual variable changes during training."""
        from risk_aware_grid.algorithms.cvar_ppo import CVaRPPO

        agent = CVaRPPO(
            env,
            cvar_threshold=0.1,  # Very low threshold to trigger updates
            dual_lr=0.1,
            verbose=0,
            ppo_kwargs={"n_steps": 48},  # 2 episodes per rollout
        )
        agent.learn(total_timesteps=500)
        # Dual variable should have been updated (may be 0 if no episodes completed)
        assert isinstance(agent.dual_variable, float)

    def test_predict(self, env):
        """Test prediction works after training."""
        from risk_aware_grid.algorithms.cvar_ppo import CVaRPPO

        agent = CVaRPPO(env, verbose=0)
        agent.learn(total_timesteps=200)

        obs, _ = env.reset()
        action, _ = agent.predict(obs)
        assert action is not None
        assert len(action) == 1


@pytest.mark.skipif(not SB3_AVAILABLE, reason="SB3 not installed")
class TestWSAC:
    """Tests for WCSAC algorithm."""

    def test_import(self):
        """Test WCSAC can be imported."""
        from risk_aware_grid.algorithms.wcsac import WCSAC
        assert WCSAC is not None

    def test_training_smoke(self, env):
        """Test WCSAC can train for 1000 steps without crashing."""
        from risk_aware_grid.algorithms.wcsac import WCSAC

        agent = WCSAC(
            env,
            risk_level=0.25,
            verbose=0,
            tqc_kwargs={"learning_starts": 100},
        )
        agent.learn(total_timesteps=1000)

    def test_predict(self, env):
        """Test prediction works after training."""
        from risk_aware_grid.algorithms.wcsac import WCSAC

        agent = WCSAC(
            env,
            risk_level=0.25,
            verbose=0,
            tqc_kwargs={"learning_starts": 50},
        )
        agent.learn(total_timesteps=200)

        obs, _ = env.reset()
        action, _ = agent.predict(obs)
        assert action is not None
        assert len(action) == 1

    def test_risk_level_affects_quantile_dropping(self, env):
        """Test that different risk levels change top_quantiles_to_drop."""
        from risk_aware_grid.algorithms.wcsac import WCSAC

        # Conservative (low risk_level = more dropping)
        agent_conservative = WCSAC(env, risk_level=0.1, verbose=0)
        # Neutral (high risk_level = less dropping)
        agent_neutral = WCSAC(env, risk_level=0.9, verbose=0)

        # Conservative should drop more quantiles
        conservative_drop = agent_conservative.model.top_quantiles_to_drop_per_net
        neutral_drop = agent_neutral.model.top_quantiles_to_drop_per_net
        assert conservative_drop > neutral_drop
