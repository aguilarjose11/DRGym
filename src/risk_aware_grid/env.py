"""DR-Gym: Demand Response Gymnasium Environment.

This module implements the main Gymnasium environment for
dynamic credit allocation in electricity markets.
"""

from datetime import datetime, timedelta
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from risk_aware_grid.components.building_sim import BuildingSimulator
from risk_aware_grid.components.customer_response import (
    CustomerResponseModel,
    HeterogeneousCustomerModel,
)
from risk_aware_grid.components.grid_stress import GridStressCalculator
from risk_aware_grid.components.market_model import MarketModel
from risk_aware_grid.components.op_savings import OperationalSavingsGenerator
from risk_aware_grid.components.reward import RewardComputer
from risk_aware_grid.utils.config import get_default_config, merge_configs


class DemandResponseEnv(gym.Env):
    """Gymnasium environment for risk-aware dynamic credit allocation.

    Agent: Economic aggregator issuing electricity bill credits
    Goal: Minimize consumer bill risk (CVaR) while maintaining profitability

    Observation Space (32-dim for hourly mode):
        0: Current hour (0-23)
        1: Day of week (0-6)
        2: Aggregate demand (kWh)
        3: Wholesale price ($/kWh)
        4-7: Price forecast (next 4 hours)
        8: Ambient temperature (Celsius)
        9-12: Stress indicators (demand, price, thermal, overall)
        13: Available budget ($ remaining)
        14: Credit issued last step ($/kWh)
        15-24: Individual building loads (up to 10)
        25-29: Demand history (last 5 steps)
        30: Cumulative credits issued today
        31: Day within episode (0-indexed)

    Action Space:
        Continuous credit in [0, c_max] ($/kWh)

    Reward:
        Multi-objective: revenue - welfare_cost - stress_penalty
        Episode end includes CVaR penalty.
        Optional per-step budget overdraft penalty controlled by
        ``budget_overdraft_penalty`` ($/$ overdrafted; default 0.0 = disabled).
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        render_mode: Optional[str] = None,
    ):
        """Initialize the environment.

        Args:
            config: Configuration dictionary (see configs/ for examples).
            render_mode: Render mode ('human' or 'ansi').
        """
        super().__init__()

        # Merge with default config
        self.config = merge_configs(get_default_config(), config or {})
        self.render_mode = render_mode
        self.mode = self.config.get("mode", "hourly")

        # Initialize components
        self._init_components()

        # Define spaces
        self.observation_space = self._create_observation_space()
        self.action_space = spaces.Box(
            low=0.0,
            high=self.config.get("c_max", 0.10),
            shape=(1,),
            dtype=np.float32,
        )

        # Episode state
        self.current_timestep = 0
        self.episode_day = 0
        self.daily_budget_remaining = 0.0
        self.cumulative_credits_issued = 0.0
        self.episode_start_date: Optional[datetime] = None

        # History tracking
        self.demand_history: list[float] = []
        self.credit_history: list[float] = []
        self.stress_history: list[Dict[str, float]] = []

        # Cached per-timestep values (sampled once, reused everywhere)
        self._current_price: float = 0.0
        self._current_forecast: np.ndarray = np.zeros(4)

        # Random number generator
        self._rng = np.random.default_rng(self.config.get("seed", 42))

    def _init_components(self) -> None:
        """Initialize all environment components."""
        verbose = self.config.get("verbose", 1)

        self.building_sim = BuildingSimulator(
            num_buildings=self.config["num_buildings"],
            data_path=self.config.get("building_data_path"),
            verbose=verbose,
        )

        self.market_model = MarketModel(
            model_type=self.config.get("market_model", "synthetic"),
            historical_iso=self.config.get("historical_iso"),
            historical_node=self.config.get("historical_node"),
            historical_start_date=self.config.get("historical_start_date"),
            historical_end_date=self.config.get("historical_end_date"),
            verbose=verbose,
            spike_model=self.config.get("spike_model", "regime_switching"),
            spike_entry_base=self.config.get("spike_entry_base", 0.005),
            spike_exit_prob=self.config.get("spike_exit_prob", 0.15),
            spike_mean_log=self.config.get("spike_mean_log", 0.4),
            spike_std_log=self.config.get("spike_std_log", 0.8),
            temp_spike_boost=self.config.get("temp_spike_boost", 0.03),
            price_ceiling=self.config.get("price_ceiling", 9.5),
            heteroscedastic_noise=self.config.get("heteroscedastic_noise", True),
            price_elasticity_coeff=self.config.get("price_elasticity_coeff", 0.0),
            elasticity_ewma_decay=self.config.get("elasticity_ewma_decay", 0.8),
        )

        # Customer model selection
        customer_model_type = self.config.get("customer_model_type", "heterogeneous")
        if customer_model_type == "heterogeneous":
            self.customer_model = HeterogeneousCustomerModel(
                num_customers=self.config["num_buildings"],
                fatigue_rate=self.config.get("fatigue_rate", 0.1),
                min_fatigue_factor=self.config.get("min_fatigue_factor", 0.3),
                verbose=verbose,
            )
        else:
            self.customer_model = CustomerResponseModel(
                acceptance_prob=self.config.get("acceptance_probability", 0.7),
                reduction_mean=self.config.get("reduction_mean", 0.15),
                reduction_std=self.config.get("reduction_std", 0.05),
                verbose=verbose,
            )

        self.grid_stress_calc = GridStressCalculator(
            demand_threshold=self.config.get("demand_stress_threshold", 100.0),
            price_threshold=self.config.get("price_stress_threshold", 0.25),
            temperature_high=self.config.get("temperature_stress_high", 35.0),
            temperature_low=self.config.get("temperature_stress_low", 0.0),
            verbose=verbose,
        )

        self.op_savings_gen = OperationalSavingsGenerator(
            base_daily_budget=self.config.get("daily_budget_mean", 100.0),
            variability=self.config.get("daily_budget_std", 20.0)
            / self.config.get("daily_budget_mean", 100.0),
            verbose=verbose,
        )

        self.reward_computer = RewardComputer(
            alpha_revenue=self.config.get("alpha_revenue", 0.3),
            alpha_welfare=self.config.get("alpha_welfare", 0.5),
            alpha_stress=self.config.get("alpha_stress", 0.2),
            cvar_alpha=self.config.get("cvar_alpha", 0.95),
            num_buildings=self.config["num_buildings"],
            cvar_weight=self.config.get("cvar_weight", 0.3),
            verbose=verbose,
        )

        if verbose >= 1:
            print(f"[DR-Gym] Environment initialized:")
            print(f"  Mode: {self.mode}")
            print(f"  Buildings: {self.config['num_buildings']}")
            print(f"  Market: {self.config.get('market_model', 'synthetic')} "
                  f"(spike_model={self.config.get('spike_model', 'regime_switching')}, "
                  f"heteroscedastic={self.config.get('heteroscedastic_noise', True)})")
            print(f"  Customer model: {customer_model_type}")
            print(f"  Episode length: {self.config.get('episode_length_days', 1)} day(s)")
            print(f"  Budget rollover: {self.config.get('budget_rollover_rate', 0.95)}")
            demand_decay = self.config.get("demand_feedback_decay", 1.0)
            elasticity = self.config.get("price_elasticity_coeff", 0.0)
            print(f"  Demand feedback decay: {demand_decay} "
                  f"({'enabled' if demand_decay < 1.0 else 'disabled'})")
            print(f"  Price elasticity coeff: {elasticity} "
                  f"({'enabled' if elasticity > 0 else 'disabled'})")

    def _create_observation_space(self) -> spaces.Box:
        """Define observation space based on mode."""
        if self.mode == "hourly":
            obs_dim = 32  # 31 base + day_within_episode
        else:  # daily
            obs_dim = 21  # 20 base + day_within_episode

        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment for a new episode.

        Args:
            seed: Optional random seed.
            options: Optional reset options.

        Returns:
            Initial observation and info dictionary.
        """
        super().reset(seed=seed)

        # Set seed first before any random operations
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # Reset episode counters
        self.current_timestep = 0
        self.episode_day += 1

        # Reset all components with seed first
        self.op_savings_gen.reset(seed=seed)
        self.building_sim.reset(start_timestep=None, seed=seed)
        self.market_model.reset(start_date=None, seed=seed)
        self.customer_model.reset(seed=seed)

        # Sample episode start date (uses seeded _rng)
        self.episode_start_date = self._sample_start_date()

        # Sample daily budget (uses seeded op_savings_gen)
        self.daily_budget_remaining = self.op_savings_gen.get_daily_budget(
            self.episode_day
        )
        self.cumulative_credits_issued = 0.0

        # Set start timestep based on sampled date
        start_timestep = None
        if self.episode_start_date:
            day_of_year = self.episode_start_date.timetuple().tm_yday
            start_timestep = day_of_year * 24
            # Reset building sim again with correct timestep
            self.building_sim.reset(start_timestep=start_timestep, seed=seed)
            self.market_model.reset(start_date=self.episode_start_date, seed=seed)
        self.reward_computer.reset_episode()

        # Clear history
        self.demand_history = []
        self.credit_history = []
        self.stress_history = []

        # Sample price and forecast once for timestep 0
        temperature_for_price = self.building_sim.get_temperature()
        self._current_price = self.market_model.get_current_price(
            self.current_timestep, temperature=temperature_for_price
        )
        self._current_forecast = self.market_model.get_price_forecast(
            self.current_timestep, horizon=4
        )

        # Get initial observation
        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one timestep.

        Args:
            action: Credit offer action [0, c_max].

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        # Extract credit from action
        credit_offered = float(np.clip(action[0], 0, self.config.get("c_max", 0.10)))

        # Hard budget enforcement: cannot issue credit once daily budget is exhausted.
        # This creates a binding intra-day constraint: the agent must allocate its
        # finite budget across hours, incentivising selective deployment during
        # high-stress / high-price periods.
        if self.daily_budget_remaining <= 0:
            credit_offered = 0.0

        # 1. Get baseline building demand
        baseline_demand = self.building_sim.get_baseline_consumption()

        # 2. Customer response to credit offer
        accepted, reductions = self.customer_model.compute_response(
            credit_offered=credit_offered,
            baseline_demand=baseline_demand,
            num_customers=self.config["num_buildings"],
        )

        # 3. Compute actual consumption after reductions
        actual_consumption = baseline_demand - reductions
        aggregate_demand = float(actual_consumption.sum())

        # 4. Get market price (use cached value sampled at start of this timestep)
        wholesale_price = self._current_price

        # 5. Compute grid stress
        temperature = self.building_sim.get_temperature(self.current_timestep)
        stress_indicators = self.grid_stress_calc.compute_stress(
            aggregate_demand=aggregate_demand,
            wholesale_price=wholesale_price,
            temperature=temperature,
        )

        # 6. Compute reward
        retail_price = self.config.get("retail_price", 0.15)
        reward = self.reward_computer.compute_step_reward(
            wholesale_price=wholesale_price,
            credit_issued=credit_offered,
            aggregate_demand=aggregate_demand,
            actual_consumption=actual_consumption,
            actual_reductions=reductions,
            grid_stress=stress_indicators["overall_stress"],
            retail_price=retail_price,
        )

        # 7. Update budget
        # Credits issued = credit rate * total kWh reduced by accepting customers
        credits_issued_value = credit_offered * reductions.sum()
        self.daily_budget_remaining -= credits_issued_value
        self.cumulative_credits_issued += credits_issued_value

        # 7b. Budget overdraft penalty (optional).
        # The hard-cap above prevents credit once budget reaches zero, but the
        # very step that crosses zero can still push the balance slightly
        # negative (remaining < step_cost). This optional penalty adds a
        # proportional reward deduction to create a gradient that steers the
        # agent away from exhausting its budget.
        # Enable via config: budget_overdraft_penalty > 0 (try 0.05).
        overdraft_penalty_coef = self.config.get("budget_overdraft_penalty", 0.0)
        if overdraft_penalty_coef > 0.0 and self.daily_budget_remaining < 0:
            overdraft = -self.daily_budget_remaining  # positive dollars over budget
            reward -= overdraft_penalty_coef * overdraft

        # 8. Advance time
        self.current_timestep += 1
        self.building_sim.step(self.current_timestep)

        # 8a. Demand-persistence feedback: credits issued at step t reduce
        # baseline demand at steps t+1, t+2, … with exponential decay.
        # Disabled when demand_feedback_decay=1.0 (default off for legacy compat).
        demand_decay = self.config.get("demand_feedback_decay", 1.0)
        if demand_decay < 1.0:
            self.building_sim.apply_demand_reduction(reductions, decay_rate=demand_decay)

        # 8b. Price-demand elasticity: aggregate DR lowers next clearing price.
        # Disabled when price_elasticity_coeff=0.0 (default).
        elasticity = self.config.get("price_elasticity_coeff", 0.0)
        if elasticity > 0.0:
            self.market_model.apply_demand_feedback(float(reductions.sum()))

        # 8c. Budget rollover at day boundaries (multi-day episodes)
        if (
            self.mode == "hourly"
            and self.current_timestep > 0
            and self.current_timestep % 24 == 0
        ):
            rollover_rate = self.config.get("budget_rollover_rate", 0.95)
            self.daily_budget_remaining *= rollover_rate
            self.daily_budget_remaining += self.op_savings_gen.get_daily_budget(
                self.episode_day + self.current_timestep // 24
            )

        # 9. Sample price and forecast for new timestep (t+1)
        temperature_for_price = self.building_sim.get_temperature()
        self._current_price = self.market_model.get_current_price(
            self.current_timestep, temperature=temperature_for_price
        )
        self._current_forecast = self.market_model.get_price_forecast(
            self.current_timestep, horizon=4
        )

        # 10. Update history
        self.demand_history.append(aggregate_demand)
        self.credit_history.append(credit_offered)
        self.stress_history.append(stress_indicators)

        # 11. Check if episode done
        episode_length_days = self.config.get("episode_length_days", 1)
        timesteps_per_episode = episode_length_days * (24 if self.mode == "hourly" else 1)
        terminated = self.current_timestep >= timesteps_per_episode
        truncated = False

        # 12. Get next observation and info
        observation = self._get_observation()
        info = self._get_info()

        # 13. Add step-specific info
        info["accepted_customers"] = int(accepted.sum())
        info["total_reduction"] = float(reductions.sum())
        info["wholesale_price"] = wholesale_price
        info["grid_stress"] = stress_indicators["overall_stress"]
        info["budget_overdraft"] = max(0.0, -self.daily_budget_remaining)

        # 14. If episode done, compute CVaR and add to info
        if terminated:
            episode_cvar = self.reward_computer.compute_episode_cvar()
            episode_summary = self.reward_computer.get_episode_summary()

            info["episode_cvar"] = episode_cvar
            info["episode_summary"] = episode_summary

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        obs = []

        # Temporal features
        hour = self.current_timestep % 24
        obs.append(hour)  # 0: Current hour
        obs.append(self.episode_day % 7)  # 1: Day of week

        # Demand features
        aggregate_demand = self.building_sim.get_current_aggregate_demand()
        obs.append(aggregate_demand)  # 2: Aggregate demand

        # Price features (use cached values, sampled once per timestep)
        obs.append(self._current_price)  # 3: Wholesale price

        # Price forecast (next 4 timesteps, cached)
        obs.extend(self._current_forecast)  # 4-7: Price forecast

        # Weather
        temperature = self.building_sim.get_temperature(self.current_timestep)
        obs.append(temperature)  # 8: Temperature

        # Grid stress indicators
        stress = self.grid_stress_calc.compute_stress(
            aggregate_demand, self._current_price, temperature
        )
        obs.extend(
            [
                stress["demand_stress"],  # 9
                stress["price_stress"],  # 10
                stress["thermal_stress"],  # 11
                stress["overall_stress"],  # 12
            ]
        )

        # Budget
        obs.append(self.daily_budget_remaining)  # 13: Available budget

        # Last action
        last_credit = self.credit_history[-1] if self.credit_history else 0.0
        obs.append(last_credit)  # 14: Credit issued last step

        # Individual building loads (pad/truncate to 10)
        building_loads = self.building_sim.get_individual_loads()
        loads_list = list(building_loads[:10])
        if len(loads_list) < 10:
            loads_list.extend([0.0] * (10 - len(loads_list)))
        obs.extend(loads_list)  # 15-24: Individual building loads

        # Demand history (last 5 timesteps)
        if len(self.demand_history) >= 5:
            recent_demand = self.demand_history[-5:]
        else:
            recent_demand = [0.0] * (5 - len(self.demand_history)) + self.demand_history
        obs.extend(recent_demand)  # 25-29: Demand history

        # Cumulative credits issued
        obs.append(self.cumulative_credits_issued)  # 30: Cumulative credits

        # Day within episode
        obs.append(self.current_timestep // 24)  # 31: Day within episode

        return np.array(obs, dtype=np.float32)

    def _get_info(self) -> Dict[str, Any]:
        """Return auxiliary information."""
        return {
            "timestep": self.current_timestep,
            "episode_day": self.episode_day,
            "budget_remaining": self.daily_budget_remaining,
            "cumulative_credits": self.cumulative_credits_issued,
            "mode": self.mode,
        }

    def _sample_start_date(self) -> Optional[datetime]:
        """Sample random start date for episode."""
        if not self.config.get("random_start", True):
            # Use fixed start date from config
            start_str = self.config.get("start_date", "2019-01-01")
            return datetime.strptime(start_str, "%Y-%m-%d")

        # Sample random day in year
        base = datetime(2019, 1, 1)
        offset = self._rng.integers(0, 365)
        return base + timedelta(days=int(offset))

    def render(self) -> Optional[str]:
        """Render environment state."""
        if self.render_mode == "human":
            print(
                f"Timestep: {self.current_timestep:2d} | "
                f"Budget: ${self.daily_budget_remaining:.2f} | "
                f"Credits Issued: ${self.cumulative_credits_issued:.2f}"
            )
            if self.demand_history:
                print(f"Last Demand: {self.demand_history[-1]:.2f} kWh")
            if self.credit_history:
                print(f"Last Credit: ${self.credit_history[-1]:.3f}/kWh")
            return None

        elif self.render_mode == "ansi":
            lines = [
                f"=== DR-Gym Demand Response Env ===",
                f"Timestep: {self.current_timestep}",
                f"Budget Remaining: ${self.daily_budget_remaining:.2f}",
                f"Cumulative Credits: ${self.cumulative_credits_issued:.2f}",
            ]
            if self.demand_history:
                lines.append(f"Last Demand: {self.demand_history[-1]:.2f} kWh")
            if self.credit_history:
                lines.append(f"Last Credit: ${self.credit_history[-1]:.3f}/kWh")
            return "\n".join(lines)

        return None

    def close(self) -> None:
        """Clean up resources."""
        pass

    def get_episode_statistics(self) -> Dict[str, Any]:
        """Get detailed statistics for the current episode.

        Returns:
            Dictionary with comprehensive episode statistics.
        """
        stats = {
            "timesteps": self.current_timestep,
            "total_demand": sum(self.demand_history),
            "avg_demand": np.mean(self.demand_history) if self.demand_history else 0,
            "total_credits_issued": self.cumulative_credits_issued,
            "avg_credit": np.mean(self.credit_history) if self.credit_history else 0,
            "budget_utilization": 1 - (self.daily_budget_remaining / self.op_savings_gen._current_budget)
            if self.op_savings_gen._current_budget > 0
            else 0,
        }

        if self.stress_history:
            overall_stresses = [s["overall_stress"] for s in self.stress_history]
            stats["avg_grid_stress"] = np.mean(overall_stresses)
            stats["max_grid_stress"] = np.max(overall_stresses)
            stats["high_stress_hours"] = sum(1 for s in overall_stresses if s > 0.7)

        # Add reward computer summary if episode is done
        if self.current_timestep > 0:
            stats["reward_summary"] = self.reward_computer.get_episode_summary()

        return stats
