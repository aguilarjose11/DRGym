"""DR-Gym: Demand Response Gym Environment.

A Gymnasium-compatible RL environment for training agents
to manage electricity credit allocation with risk-aware objectives.
"""

from risk_aware_grid.env import DemandResponseEnv

__version__ = "0.2.0-beta"
__all__ = ["DemandResponseEnv"]
