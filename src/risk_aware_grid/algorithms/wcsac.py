"""Worst-Case Soft Actor-Critic (WCSAC) algorithm.

Extends SB3-contrib TQC (Truncated Quantile Critics) to optimize
the mean of the bottom risk_level fraction of quantiles, producing
a worst-case-aware policy for CVaR optimization.
"""

from typing import Any, Dict, Optional

import numpy as np
import torch as th
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback


class WCSACCallback(BaseCallback):
    """Callback for tracking WCSAC-specific metrics."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._episode_cvars: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode_cvar" in info:
                self._episode_cvars.append(info["episode_cvar"])
        return True

    def _on_rollout_end(self) -> None:
        if self._episode_cvars:
            self.logger.record("wcsac/mean_cvar", np.mean(self._episode_cvars))
            self._episode_cvars.clear()


class WCSAC:
    """Worst-Case Soft Actor-Critic for CVaR-aware policy optimization.

    Builds on TQC (Truncated Quantile Critics) from sb3-contrib. Instead of
    using the mean of all quantiles for the critic value, WCSAC uses only the
    bottom `risk_level` fraction of quantiles, optimizing for worst-case
    performance.

    This is implemented by modifying the number of quantiles dropped in TQC:
    TQC already supports `top_quantiles_to_drop_per_net`; by setting this
    to drop the top (1 - risk_level) fraction, we effectively optimize
    the CVaR of the return distribution.
    """

    def __init__(
        self,
        env,
        risk_level: float = 0.25,
        n_quantiles: int = 25,
        n_critics: int = 2,
        tqc_kwargs: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
    ):
        """Initialize WCSAC.

        Args:
            env: Gymnasium environment.
            risk_level: Fraction of bottom quantiles to use (0,1].
                        E.g., 0.25 means optimize over worst 25% of outcomes.
            n_quantiles: Number of quantiles per critic network.
            n_critics: Number of critic networks.
            tqc_kwargs: Additional keyword arguments for TQC.
            verbose: Verbosity level.
        """
        self.risk_level = risk_level
        self.n_quantiles = n_quantiles
        self.n_critics = n_critics

        # Compute how many top quantiles to drop to achieve the risk level
        # Total quantiles = n_quantiles * n_critics
        # We want to keep only risk_level fraction
        total_quantiles = n_quantiles * n_critics
        quantiles_to_keep = max(1, int(total_quantiles * risk_level))
        top_to_drop = total_quantiles - quantiles_to_keep

        self.callback = WCSACCallback(verbose=verbose)

        tqc_kwargs = tqc_kwargs or {}
        # n_quantiles and n_critics are policy_kwargs in sb3-contrib TQC
        policy_kwargs = tqc_kwargs.pop("policy_kwargs", {})
        policy_kwargs.setdefault("n_quantiles", n_quantiles)
        policy_kwargs.setdefault("n_critics", n_critics)

        self.model = TQC(
            "MlpPolicy",
            env,
            top_quantiles_to_drop_per_net=top_to_drop // n_critics,
            policy_kwargs=policy_kwargs,
            verbose=verbose,
            **tqc_kwargs,
        )

    def learn(self, total_timesteps: int, **kwargs) -> "WCSAC":
        """Train the WCSAC agent.

        Args:
            total_timesteps: Total training timesteps.
            **kwargs: Additional arguments passed to TQC.learn().

        Returns:
            self
        """
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=self.callback,
            **kwargs,
        )
        return self

    def predict(self, observation, **kwargs):
        """Predict action for a given observation."""
        return self.model.predict(observation, **kwargs)

    def save(self, path: str) -> None:
        """Save model to disk."""
        self.model.save(path)

    @classmethod
    def load(cls, path: str, env=None, **kwargs) -> "WCSAC":
        """Load model from disk."""
        instance = cls.__new__(cls)
        instance.model = TQC.load(path, env=env, **kwargs)
        instance.risk_level = 0.25
        instance.callback = WCSACCallback()
        return instance
