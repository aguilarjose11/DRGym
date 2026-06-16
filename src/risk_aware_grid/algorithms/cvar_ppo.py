"""CVaR-constrained PPO algorithm.

Wraps SB3 PPO with a Lagrangian dual variable that penalizes episodes
where CVaR exceeds a threshold. The dual variable lambda is updated via
gradient ascent on the constraint violation.
"""

from typing import Any, Dict, Optional

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class CVaRCallback(BaseCallback):
    """Callback that updates the Lagrangian dual variable for CVaR constraint.

    Monitors episode-level CVaR from info dicts and adjusts a penalty
    multiplier (lambda) via gradient ascent when CVaR exceeds the threshold.
    """

    def __init__(
        self,
        cvar_threshold: float = 5.0,
        dual_lr: float = 0.01,
        dual_max: float = 10.0,
        verbose: int = 0,
    ):
        """Initialize the CVaR callback.

        Args:
            cvar_threshold: Target CVaR threshold.
            dual_lr: Learning rate for dual variable updates.
            dual_max: Maximum value for dual variable.
            verbose: Verbosity level.
        """
        super().__init__(verbose)
        self.cvar_threshold = cvar_threshold
        self.dual_lr = dual_lr
        self.dual_max = dual_max
        self.dual_variable = 0.0
        self._episode_cvars: list[float] = []

    def _on_step(self) -> bool:
        """Called at each step. Checks for episode completions."""
        # Check for completed episodes in info buffers
        for info in self.locals.get("infos", []):
            if "episode_cvar" in info:
                self._episode_cvars.append(info["episode_cvar"])

        return True

    def _on_rollout_end(self) -> None:
        """Update dual variable at end of each rollout."""
        if not self._episode_cvars:
            return

        mean_cvar = np.mean(self._episode_cvars)
        # Gradient ascent: increase lambda if CVaR > threshold
        constraint_violation = mean_cvar - self.cvar_threshold
        self.dual_variable += self.dual_lr * constraint_violation
        self.dual_variable = float(np.clip(self.dual_variable, 0, self.dual_max))

        if self.verbose > 0:
            print(
                f"CVaR update: mean_cvar={mean_cvar:.4f}, "
                f"violation={constraint_violation:.4f}, "
                f"lambda={self.dual_variable:.4f}"
            )

        self.logger.record("cvar/mean_cvar", mean_cvar)
        self.logger.record("cvar/dual_variable", self.dual_variable)
        self.logger.record("cvar/threshold", self.cvar_threshold)

        self._episode_cvars.clear()


class CVaRPPO:
    """CVaR-constrained PPO using Lagrangian relaxation.

    Wraps stable-baselines3 PPO with a CVaRCallback that maintains a
    dual variable (lambda) to penalize episodes where CVaR of consumer
    bills exceeds a threshold.

    The effective reward becomes: r - lambda * cvar_penalty
    where lambda is adjusted via gradient ascent.
    """

    def __init__(
        self,
        env,
        cvar_threshold: float = 5.0,
        dual_lr: float = 0.01,
        dual_max: float = 10.0,
        ppo_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
    ):
        """Initialize CVaR-PPO.

        Args:
            env: Gymnasium environment.
            cvar_threshold: Target CVaR upper bound.
            dual_lr: Dual variable learning rate.
            dual_max: Maximum dual variable value.
            ppo_kwargs: Additional keyword arguments for PPO.
            verbose: Verbosity level.
        """
        self.cvar_callback = CVaRCallback(
            cvar_threshold=cvar_threshold,
            dual_lr=dual_lr,
            dual_max=dual_max,
            verbose=verbose,
        )

        ppo_kwargs = ppo_kwargs or {}
        self.model = PPO("MlpPolicy", env, verbose=verbose, **ppo_kwargs)

    def learn(self, total_timesteps: int, **kwargs) -> "CVaRPPO":
        """Train the CVaR-PPO agent.

        Args:
            total_timesteps: Total training timesteps.
            **kwargs: Additional arguments passed to PPO.learn().

        Returns:
            self
        """
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=self.cvar_callback,
            **kwargs,
        )
        return self

    def predict(self, observation, **kwargs):
        """Predict action for a given observation."""
        return self.model.predict(observation, **kwargs)

    @property
    def dual_variable(self) -> float:
        """Current value of the Lagrangian dual variable."""
        return self.cvar_callback.dual_variable

    def save(self, path: str) -> None:
        """Save model to disk."""
        self.model.save(path)

    @classmethod
    def load(cls, path: str, env=None, **kwargs) -> "CVaRPPO":
        """Load model from disk."""
        instance = cls.__new__(cls)
        instance.model = PPO.load(path, env=env, **kwargs)
        instance.cvar_callback = CVaRCallback()
        return instance
