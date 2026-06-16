"""Building Simulator component wrapping CityLearn.

This module provides a wrapper around CityLearn's building simulation
to generate realistic building energy consumption profiles.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    from citylearn.citylearn import CityLearnEnv
    from citylearn.data import DataSet

    CITYLEARN_AVAILABLE = True
except ImportError:
    CITYLEARN_AVAILABLE = False


@dataclass
class BuildingState:
    """State of buildings at a given timestep."""

    aggregate_demand: float  # Total demand across all buildings (kWh)
    individual_demands: np.ndarray  # Demand per building (kWh)
    baseline_consumption: np.ndarray  # What demand would be without intervention
    temperature: float  # Ambient temperature (Celsius)
    hour: int  # Hour of day (0-23)
    day_of_year: int  # Day of year (1-365)


class BuildingSimulator:
    """Wrapper around CityLearn for building energy simulation.

    This class provides a simplified interface to CityLearn's building
    models, extracting aggregate and individual demand metrics for use
    in the risk-aware credit allocation environment.

    If CityLearn is not available, a synthetic fallback is used that
    generates realistic-looking demand profiles.
    """

    def __init__(
        self,
        num_buildings: int = 5,
        data_path: Optional[str] = None,
        schema_name: Optional[str] = None,
        use_citylearn: bool = True,
        verbose: int = 0,
    ):
        """Initialize the building simulator.

        Args:
            num_buildings: Number of buildings to simulate.
            data_path: Path to CityLearn data directory.
            schema_name: Name of CityLearn schema/dataset to use.
            use_citylearn: Whether to use CityLearn (if available).
        """
        self.num_buildings = num_buildings
        self.data_path = data_path
        self.use_citylearn = use_citylearn and CITYLEARN_AVAILABLE
        self.verbose = verbose

        self._current_timestep = 0
        self._current_day = 0
        self._rng = np.random.default_rng()
        self._building_params: list = []

        # Storage for current state
        self._current_demands: np.ndarray = np.zeros(num_buildings)
        self._baseline_consumption: np.ndarray = np.zeros(num_buildings)
        self._temperature: float = 20.0

        # Per-building demand multipliers for DR persistence feedback.
        # Values in (0, 1] — 1.0 means no reduction in effect.
        # Updated by apply_demand_reduction(); reset to ones on reset().
        self._demand_multipliers: np.ndarray = np.ones(num_buildings)

        # CityLearn environment (if available)
        self._citylearn_env: Optional[CityLearnEnv] = None

        if self.use_citylearn:
            self._init_citylearn(schema_name)
        # Synthetic params initialized in reset with seed

    def _init_citylearn(self, schema_name: Optional[str]) -> None:
        """Initialize CityLearn environment."""
        try:
            dataset = DataSet()

            # Use default dataset if not specified
            if schema_name is None:
                available = dataset.get_dataset_names()
                # Prefer smaller datasets for initial implementation
                preferred = [
                    "citylearn_challenge_2022_phase_1",
                    "citylearn_challenge_2022_phase_2",
                    "baeda_3dem",
                ]
                for name in preferred:
                    if name in available:
                        schema_name = name
                        break
                if schema_name is None and available:
                    schema_name = available[0]

            if schema_name:
                schema = dataset.get_schema(schema_name)
                # Limit to requested number of buildings
                if "buildings" in schema:
                    building_keys = list(schema["buildings"].keys())
                    if len(building_keys) < self.num_buildings:
                        # CityLearn dataset has fewer buildings than requested;
                        # fall back to synthetic mode so num_buildings is honoured.
                        if self.verbose >= 1:
                            import warnings
                            warnings.warn(
                                f"CityLearn dataset '{schema_name}' has only "
                                f"{len(building_keys)} buildings but {self.num_buildings} "
                                f"requested. Falling back to synthetic mode.",
                                UserWarning,
                            )
                        self.use_citylearn = False
                        self._init_synthetic()
                        return
                    if len(building_keys) > self.num_buildings:
                        schema["buildings"] = {
                            k: schema["buildings"][k]
                            for k in building_keys[: self.num_buildings]
                        }

                self._citylearn_env = CityLearnEnv(schema=schema)
                self.num_buildings = len(self._citylearn_env.buildings)
                self._current_demands = np.zeros(self.num_buildings)
                self._baseline_consumption = np.zeros(self.num_buildings)
                print(f"CityLearn initialized with {self.num_buildings} buildings using dataset: {schema_name}")
            else:
                print("No CityLearn datasets available, using synthetic mode")
                self.use_citylearn = False
                self._init_synthetic()
        except Exception as e:
            print(f"CityLearn initialization failed: {e}. Using synthetic mode.")
            self.use_citylearn = False
            self._init_synthetic()

    def _init_synthetic(self) -> None:
        """Initialize synthetic building profiles."""
        if self.verbose >= 1:
            import warnings
            warnings.warn(
                "[DR-Gym] BuildingSimulator using synthetic demand profiles. "
                "Install CityLearn for realistic building data.",
                stacklevel=2,
            )
        # Generate synthetic building parameters for realistic profiles
        # Each building has: base load, peak multiplier, peak hours,
        # and temperature sensitivity (CDH/HDH)
        self._building_params = []
        for _ in range(self.num_buildings):
            params = {
                "base_load": self._rng.uniform(1.0, 3.0),  # kWh baseline
                "peak_multiplier": self._rng.uniform(1.5, 3.0),
                "morning_peak_hour": self._rng.integers(6, 9),
                "evening_peak_hour": self._rng.integers(17, 21),
                "variability": self._rng.uniform(0.1, 0.3),
                "cooling_sensitivity": self._rng.uniform(0.05, 0.15),
                "heating_sensitivity": self._rng.uniform(0.03, 0.10),
            }
            self._building_params.append(params)

    # Maximum number of hourly timesteps in CityLearn's annual dataset
    CITYLEARN_MAX_TIMESTEPS = 8760

    def reset(self, start_timestep: Optional[int] = None, seed: Optional[int] = None) -> BuildingState:
        """Reset the building simulator.

        Args:
            start_timestep: Optional starting timestep (0-8759 for hourly annual).
            seed: Optional random seed for reproducibility.

        Returns:
            Initial building state.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._current_timestep = start_timestep or 0
        self._current_day = self._current_timestep // 24

        # Reset demand multipliers to 1.0 (no DR reduction in effect)
        self._demand_multipliers = np.ones(self.num_buildings)

        if self.use_citylearn and self._citylearn_env is not None:
            self._citylearn_env.reset()
            # Advance to start timestep if specified, leaving room for a
            # full 24-step episode within the annual data boundary.
            if start_timestep and start_timestep > 0:
                max_safe_start = self.CITYLEARN_MAX_TIMESTEPS - 25
                capped = min(start_timestep, max_safe_start)
                for _ in range(capped):
                    self._citylearn_env.step([[0]] * self.num_buildings)
        else:
            # Reinitialize synthetic building params with new seed
            self._init_synthetic()

        # Get initial state
        self._update_state()
        return self.get_current_state()

    def step(self, timestep: int) -> BuildingState:
        """Advance simulation by one timestep.

        Args:
            timestep: Current timestep index.

        Returns:
            Updated building state.
        """
        self._current_timestep = timestep
        self._current_day = timestep // 24

        if self.use_citylearn and self._citylearn_env is not None:
            # CityLearn has finite annual data (8760 hourly steps).
            # If we've reached the end, reset to wrap around.
            cl_ts = getattr(self._citylearn_env, 'time_step', 0)
            cl_max = getattr(
                self._citylearn_env, 'time_steps',
                self.CITYLEARN_MAX_TIMESTEPS,
            )
            if cl_ts >= cl_max - 1:
                self._citylearn_env.reset()
            # Step CityLearn with no actions (we just observe demand)
            obs, _, _, _, _ = self._citylearn_env.step([[0]] * self.num_buildings)

        self._update_state()
        return self.get_current_state()

    def _update_state(self) -> None:
        """Update internal state variables."""
        hour = self._current_timestep % 24

        if self.use_citylearn and self._citylearn_env is not None:
            # Extract demands from CityLearn
            # Use non_shiftable_load for baseline demand (appliances, lights, etc.)
            # This represents the consumption that cannot be shifted by building controls
            demands = []
            for building in self._citylearn_env.buildings:
                # Try non_shiftable_load first (baseline demand)
                if hasattr(building, 'non_shiftable_load') and building.non_shiftable_load is not None:
                    load = building.non_shiftable_load
                    if len(load) > 0:
                        demand = float(load[-1])
                    else:
                        demand = 0.0
                # Fallback to net_electricity_consumption
                elif hasattr(building, 'net_electricity_consumption'):
                    consumption = building.net_electricity_consumption
                    if consumption is not None and len(consumption) > 0:
                        demand = float(consumption[-1])
                    else:
                        demand = 0.0
                else:
                    demand = 0.0
                demands.append(max(0.0, demand))
            self._current_demands = np.array(demands)
            self._baseline_consumption = self._current_demands.copy()

            # Get temperature from first building's weather
            if self._citylearn_env.buildings:
                weather = self._citylearn_env.buildings[0].weather
                if weather:
                    # Try to get temperature from the full annual data using timestep index
                    # The private attribute has full year data indexed by timestep
                    if hasattr(weather, '_outdoor_dry_bulb_temperature'):
                        temp_data = weather._outdoor_dry_bulb_temperature
                        if temp_data is not None and len(temp_data) > self._current_timestep:
                            self._temperature = float(temp_data[self._current_timestep])
                    # Fallback to public attribute (simulation log)
                    elif hasattr(weather, "outdoor_dry_bulb_temperature"):
                        temp_data = weather.outdoor_dry_bulb_temperature
                        if temp_data is not None and len(temp_data) > 0:
                            self._temperature = float(temp_data[-1])
        else:
            # Generate synthetic demands
            self._generate_synthetic_demands(hour)

    def _generate_synthetic_demands(self, hour: int) -> None:
        """Generate synthetic building demand profiles with temperature coupling.

        Temperature is generated first, then used for CDH/HDH-based
        demand coupling (cooling/heating degree hours).

        Args:
            hour: Hour of day (0-23).
        """
        # 1. Generate synthetic temperature FIRST (seasonal + daily pattern)
        day_of_year = (self._current_timestep // 24) % 365
        # Seasonal component (warmer in summer)
        seasonal = 15 + 15 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
        # Daily component (warmer in afternoon)
        daily = 5 * np.sin(2 * np.pi * (hour - 6) / 24)
        # Random noise
        noise = self._rng.normal(0, 2)
        self._temperature = seasonal + daily + noise

        # 2. Compute cooling/heating degree hours
        cdh = max(0.0, self._temperature - 22.0)  # Cooling above 22C
        hdh = max(0.0, 18.0 - self._temperature)  # Heating below 18C

        # 3. Generate demands with temperature coupling
        demands = []
        for params in self._building_params:
            # Base load with time-of-day pattern
            base = params["base_load"]

            # Morning peak
            morning_dist = abs(hour - params["morning_peak_hour"])
            morning_factor = max(0, 1 - morning_dist / 4) * (params["peak_multiplier"] - 1)

            # Evening peak
            evening_dist = abs(hour - params["evening_peak_hour"])
            evening_factor = max(0, 1 - evening_dist / 4) * (params["peak_multiplier"] - 1)

            # Night reduction
            night_factor = 0.0
            if hour < 6 or hour > 22:
                night_factor = -0.3

            # Combine factors
            multiplier = 1 + morning_factor + evening_factor + night_factor

            # Add random variability
            noise = self._rng.normal(0, params["variability"])
            base_demand = base * multiplier * (1 + noise)

            # Temperature-demand coupling via CDH/HDH
            temp_demand = (
                params["cooling_sensitivity"] * cdh
                + params["heating_sensitivity"] * hdh
            )

            demand = base_demand + temp_demand
            demands.append(max(0.1, demand))

        self._current_demands = np.array(demands)
        self._baseline_consumption = self._current_demands.copy()

    def get_current_state(self) -> BuildingState:
        """Get the current building state.

        Returns:
            Current BuildingState object.
        """
        return BuildingState(
            aggregate_demand=float(self._current_demands.sum()),
            individual_demands=self._current_demands.copy(),
            baseline_consumption=self._baseline_consumption.copy(),
            temperature=self._temperature,
            hour=self._current_timestep % 24,
            day_of_year=(self._current_timestep // 24) % 365 + 1,
        )

    def get_baseline_consumption(self) -> np.ndarray:
        """Get baseline consumption without any demand response.

        Returns:
            Array of baseline consumption per building.
        """
        return self._baseline_consumption.copy()

    def get_current_aggregate_demand(self) -> float:
        """Get current total aggregate demand, accounting for DR persistence.

        When demand_feedback_decay < 1.0, this returns demands scaled by
        _demand_multipliers, which carry forward the effect of prior DR credits.
        Returns the raw sum when all multipliers are 1.0 (default / feedback off).

        Returns:
            Total demand across all buildings (kWh).
        """
        return float((self._current_demands * self._demand_multipliers).sum())

    def get_individual_loads(self) -> np.ndarray:
        """Get individual building loads, accounting for DR persistence.

        Returns:
            Array of demand per building (kWh), multiplier-adjusted.
        """
        return self._current_demands * self._demand_multipliers

    def apply_demand_reduction(
        self,
        reductions: np.ndarray,
        decay_rate: float = 0.9,
    ) -> None:
        """Apply demand reductions and update per-building DR persistence multipliers.

        The multiplier evolves as:
            m_{t+1} = m_t * decay_rate + (1 - delta_t) * (1 - decay_rate)
        where delta_t = reduction_t / baseline_demand_t, clipped to [0, 0.5].

        At decay_rate=1.0 this is a no-op (backward-compatible).
        At decay_rate=0.9 the half-life of a reduction is approximately 7 hours,
        consistent with the 2-8 hour range from LBNL DR elasticity studies.

        Note: get_baseline_consumption() is intentionally unaffected — customer
        response is always computed relative to the true raw profile, not the
        multiplier-adjusted profile, to avoid compounding reductions.

        Args:
            reductions: Per-building demand reduction array (kWh),
                length num_buildings.
            decay_rate: Exponential decay per step. Range [0, 1].
                1.0 = no-op (disabled); 0.9 = ~7 h half-life (recommended).
        """
        if decay_rate >= 1.0:
            return  # disabled — no change to multipliers

        baseline = self._baseline_consumption + 1e-6  # avoid div/0
        delta = np.clip(reductions / baseline, 0.0, 0.5)
        self._demand_multipliers = (
            self._demand_multipliers * decay_rate
            + (1.0 - delta) * (1.0 - decay_rate)
        )

    def get_temperature(self, timestep: Optional[int] = None) -> float:
        """Get ambient temperature.

        Args:
            timestep: Optional timestep (uses current if not specified).

        Returns:
            Temperature in Celsius.
        """
        return self._temperature

    def get_daily_profile(self, day: Optional[int] = None) -> np.ndarray:
        """Get the demand profile for a full day.

        Args:
            day: Day index (uses current day if not specified).

        Returns:
            Array of shape (24,) with hourly aggregate demands.
        """
        if day is None:
            day = self._current_day

        # Store current state
        saved_timestep = self._current_timestep

        # Generate profile for the day
        profile = []
        start_hour = day * 24
        for hour in range(24):
            self._current_timestep = start_hour + hour
            self._update_state()
            profile.append(self._current_demands.sum())

        # Restore state
        self._current_timestep = saved_timestep
        self._update_state()

        return np.array(profile)
