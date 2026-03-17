"""Market Model component for wholesale electricity prices.

This module generates wholesale electricity prices using either
synthetic models or historical data via gridstatus.
"""

from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    import gridstatus

    GRIDSTATUS_AVAILABLE = True
except ImportError:
    GRIDSTATUS_AVAILABLE = False


# Hour-of-day noise multipliers capturing intraday price heteroscedasticity.
# Real electricity markets exhibit ~40-80% higher variance during morning ramp
# (7-9 AM) and evening peak (6-9 PM) relative to overnight hours.
# Values calibrated to Weron (2014) Table 2 statistics for CAISO and Nord Pool.
_HOUR_SIGMA_MULTIPLIERS = np.array([
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,   # 0-5 AM: off-peak, low variance
    1.2, 1.5, 1.8, 1.5, 1.2, 1.0,   # 6-11 AM: morning ramp (peak 8 AM)
    1.0, 1.0, 1.0, 1.0, 1.2, 1.5,   # 12-5 PM: midday flat, evening ramp
    1.8, 1.8, 1.6, 1.4, 1.2, 1.0,   # 6-11 PM: evening peak (peak 6-7 PM)
])


class MarketModel:
    """Model for wholesale electricity price dynamics.

    Generates realistic wholesale electricity prices using:
    - Time-of-use patterns (peak/off-peak/shoulder)
    - AR(1) autocorrelated noise with hour-of-day heteroscedasticity
    - Markov regime-switching spike storms for extreme events
    - Price-demand elasticity feedback (optional)

    Future versions can integrate real historical data from
    CAISO, ERCOT, or PJM via the gridstatus API.
    """

    def __init__(
        self,
        model_type: str = "synthetic",
        base_price: float = 0.10,
        spike_probability: float = 0.01,
        spike_magnitude_range: tuple = (0.3, 0.6),
        ar_coefficient: float = 0.9,
        noise_std: float = 0.02,
        historical_iso: Optional[str] = None,
        historical_node: Optional[str] = None,
        historical_start_date: Optional[str] = None,
        historical_end_date: Optional[str] = None,
        cache_dir: str = "data/market_prices",
        verbose: int = 0,
        # Regime-switching spike model parameters
        spike_model: str = "regime_switching",
        spike_entry_base: float = 0.005,
        spike_exit_prob: float = 0.15,
        spike_mean_log: float = 0.4,
        spike_std_log: float = 0.8,
        temp_spike_boost: float = 0.03,
        price_ceiling: float = 9.5,
        heteroscedastic_noise: bool = True,
        price_elasticity_coeff: float = 0.001,
        elasticity_ewma_decay: float = 0.8,
    ):
        """Initialize the market model.

        Args:
            model_type: Type of price model ('synthetic' or 'historical').
            base_price: Base wholesale price ($/kWh).
            spike_probability: Probability of price spike per hour (Bernoulli only).
            spike_magnitude_range: (min, max) spike magnitude ($/kWh) (Bernoulli only).
            ar_coefficient: AR(1) coefficient for price persistence.
            noise_std: Base standard deviation of AR(1) noise ($/kWh).
            historical_iso: ISO for historical data ('CAISO' or 'ERCOT').
            historical_node: Pricing node/hub for historical data.
            historical_start_date: Start date for historical data (YYYY-MM-DD).
            historical_end_date: End date for historical data (YYYY-MM-DD).
            cache_dir: Directory for caching downloaded price data.
            heteroscedastic_noise: If True, scale AR(1) noise by hour-of-day
                multipliers to capture intraday volatility patterns (Weron 2014).
            price_elasticity_coeff: Coefficient λ ($/kWh per kWh) for
                demand-price feedback. Set to 0.0 to disable. A 15 kWh
                aggregate reduction with λ=0.001 lowers price by ~$0.015/kWh.
            elasticity_ewma_decay: Exponential decay for the reduction EWMA
                used in price-demand feedback (0.0=no memory, 1.0=permanent).
        """
        self.model_type = model_type
        self.base_price = base_price
        self.spike_probability = spike_probability
        self.spike_magnitude_range = spike_magnitude_range
        self.ar_coefficient = ar_coefficient
        self.noise_std = noise_std
        self.verbose = verbose

        # Regime-switching parameters
        self.spike_model = spike_model
        self.spike_entry_base = spike_entry_base
        self.spike_exit_prob = spike_exit_prob
        self.spike_mean_log = spike_mean_log
        self.spike_std_log = spike_std_log
        self.temp_spike_boost = temp_spike_boost
        self.price_ceiling = price_ceiling
        self._regime = "normal"

        # Heteroscedastic noise
        self.heteroscedastic_noise = heteroscedastic_noise

        # Price-demand elasticity feedback
        self.price_elasticity_coeff = price_elasticity_coeff
        self.elasticity_ewma_decay = elasticity_ewma_decay
        self._reduction_ewma: float = 0.0  # EWMA of recent aggregate reductions (kWh)

        # Historical data config
        self.historical_iso = historical_iso
        self.historical_node = historical_node
        self.historical_start_date = historical_start_date
        self.historical_end_date = historical_end_date
        self.cache_dir = Path(cache_dir)

        self._rng = np.random.default_rng()
        self._ar_state = 0.0  # Current AR(1) state
        self._price_history: list[float] = []
        self._current_day = 0

        # Historical data array (loaded on demand)
        self._historical_prices: Optional[np.ndarray] = None
        self._historical_start_idx: int = 0

        if self.model_type == "historical":
            self._load_historical_data()
        elif self.verbose >= 1:
            import warnings
            warnings.warn(
                "[DR-Gym] MarketModel using synthetic prices "
                f"(spike_model={self.spike_model}). "
                "Set model_type='historical' for real data.",
                stacklevel=2,
            )

    def reset(self, start_date: Optional[datetime] = None, seed: Optional[int] = None) -> None:
        """Reset the market model.

        Args:
            start_date: Optional starting date for historical data.
            seed: Optional random seed for reproducibility.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._ar_state = 0.0
        self._price_history = []
        self._current_day = 0
        self._regime = "normal"
        self._reduction_ewma = 0.0

        if start_date is not None:
            self._current_day = start_date.timetuple().tm_yday

    def get_current_price(
        self, timestep: int, temperature: Optional[float] = None
    ) -> float:
        """Get the wholesale price at the current timestep.

        Args:
            timestep: Current timestep (hour index).
            temperature: Optional ambient temperature for regime-switching model.

        Returns:
            Wholesale price in $/kWh.
        """
        if self.model_type == "historical" and self._historical_prices is not None:
            return self._get_historical_price(timestep)
        else:
            return self._get_synthetic_price(timestep, temperature=temperature)

    def _get_synthetic_price(
        self, timestep: int, temperature: Optional[float] = None
    ) -> float:
        """Generate synthetic wholesale price.

        Supports two spike models:
        - "regime_switching": Markov regime with correlated spike storms
        - "bernoulli": Legacy independent spike model

        Args:
            timestep: Current timestep (hour index).
            temperature: Optional ambient temperature for regime-switching model.

        Returns:
            Synthetic wholesale price in $/kWh.
        """
        hour = timestep % 24

        # Time-of-use base price
        tou_price = self._get_tou_price(hour)

        # AR(1) noise component with optional hour-of-day heteroscedasticity.
        # Weron (2014) documents 40-80% higher variance during morning ramp
        # and evening peak hours in real day-ahead electricity markets.
        sigma = self.noise_std
        if self.heteroscedastic_noise:
            sigma = sigma * _HOUR_SIGMA_MULTIPLIERS[hour]
        noise = self._rng.normal(0, sigma)
        self._ar_state = self.ar_coefficient * self._ar_state + noise

        # Compute spike based on model type
        spike = 0.0
        if self.spike_model == "regime_switching":
            spike = self._regime_switching_spike(hour, temperature)
        else:
            # Legacy bernoulli model
            if self._rng.random() < self.spike_probability:
                spike = self._rng.uniform(*self.spike_magnitude_range)
                if 17 <= hour <= 21:
                    spike *= 1.5

        # Combine components
        price = tou_price + self._ar_state + spike

        # Price-demand elasticity feedback: aggregate DR reduces clearing price.
        # p_t^adj = p_t - λ * ξ_{t-1}^reduction
        # where ξ is an EWMA of recent aggregate demand reductions (kWh).
        if self.price_elasticity_coeff > 0.0 and self._reduction_ewma > 0.0:
            price -= self.price_elasticity_coeff * self._reduction_ewma

        # Clamp to valid range
        price = max(0.02, min(price, self.price_ceiling))

        # Store in history
        self._price_history.append(price)

        return price

    def _regime_switching_spike(
        self, hour: int, temperature: Optional[float] = None
    ) -> float:
        """Compute spike using Markov regime-switching model.

        Args:
            hour: Hour of day (0-23).
            temperature: Optional ambient temperature.

        Returns:
            Spike component in $/kWh (0 if in normal regime).
        """
        # Compute entry probability with temperature boost
        entry_prob = self.spike_entry_base
        if temperature is not None and (temperature > 38 or temperature < -5):
            entry_prob += self.temp_spike_boost
        # Higher entry probability during peak hours
        if 17 <= hour <= 21:
            entry_prob *= 2.0

        # Regime transitions
        if self._regime == "normal":
            if self._rng.random() < entry_prob:
                self._regime = "spike_storm"
        else:  # spike_storm
            if self._rng.random() < self.spike_exit_prob:
                self._regime = "normal"

        # Generate spike if in spike_storm regime
        if self._regime == "spike_storm":
            spike = np.exp(
                self._rng.normal(self.spike_mean_log, self.spike_std_log)
            )
            return spike

        return 0.0

    def _get_tou_price(self, hour: int) -> float:
        """Get time-of-use base price for an hour.

        Args:
            hour: Hour of day (0-23).

        Returns:
            TOU base price in $/kWh.
        """
        # Off-peak: midnight to 7am, 11pm to midnight
        if hour < 7 or hour >= 23:
            return self.base_price * 0.8  # 0.08 $/kWh

        # Peak: 5pm to 9pm
        if 17 <= hour < 21:
            return self.base_price * 1.8  # 0.18 $/kWh

        # Shoulder: everything else
        return self.base_price * 1.2  # 0.12 $/kWh

    def get_price_forecast(self, timestep: int, horizon: int = 4) -> np.ndarray:
        """Get price forecast for future timesteps.

        For synthetic mode: uses TOU base price plus projected AR(1) state.
        For historical mode: uses moving average of recent prices as baseline
        with known future TOU pattern weighting.

        Args:
            timestep: Current timestep.
            horizon: Number of future timesteps to forecast.

        Returns:
            Array of forecasted prices.
        """
        if self.model_type == "historical" and self._historical_prices is not None:
            return self._get_historical_forecast(timestep, horizon)

        forecasts = []
        for h in range(horizon):
            future_hour = (timestep + h + 1) % 24
            # Use TOU pattern as base forecast
            base_forecast = self._get_tou_price(future_hour)
            # Project AR(1) state forward: E[AR_{t+h}] = rho^(h+1) * AR_t
            ar_projection = (self.ar_coefficient ** (h + 1)) * self._ar_state
            forecast = max(0.02, min(base_forecast + ar_projection, 1.0))
            forecasts.append(forecast)

        return np.array(forecasts)

    def get_daily_price_profile(self, day: Optional[int] = None) -> np.ndarray:
        """Get the price profile for a full day.

        Args:
            day: Day index (optional, for historical data mode).

        Returns:
            Array of shape (24,) with hourly prices.
        """
        prices = []
        base_timestep = (day or 0) * 24
        for hour in range(24):
            prices.append(self._get_tou_price(hour))
        return np.array(prices)

    def apply_demand_feedback(self, total_reduction_kwh: float) -> None:
        """Update the demand-reduction EWMA used for price-elasticity feedback.

        Call this after each env.step() with the aggregate demand reduction
        achieved that hour. The EWMA is used in the next call to
        get_current_price() to lower the synthetic clearing price.

        Setting price_elasticity_coeff=0.0 effectively disables this feature.

        Args:
            total_reduction_kwh: Total demand reduction across all buildings
                (kWh) achieved in the current timestep.
        """
        self._reduction_ewma = (
            self.elasticity_ewma_decay * self._reduction_ewma
            + (1.0 - self.elasticity_ewma_decay) * total_reduction_kwh
        )

    def get_price_statistics(self) -> dict:
        """Get statistics on price history.

        Returns:
            Dictionary with price statistics.
        """
        if not self._price_history:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}

        prices = np.array(self._price_history)
        return {
            "mean": float(prices.mean()),
            "std": float(prices.std()),
            "min": float(prices.min()),
            "max": float(prices.max()),
        }

    # --- Historical price data methods ---

    def _load_historical_data(self) -> None:
        """Load historical price data from cache or gridstatus API.

        Downloads data using gridstatus and caches locally as a parquet file.
        Falls back to synthetic if data is unavailable.
        """
        iso_name = self.historical_iso or "CAISO"
        node = self.historical_node
        start = self.historical_start_date or "2019-01-01"
        end = self.historical_end_date or "2019-12-31"

        # Check cache first
        cache_file = self.cache_dir / f"{iso_name}_{start}_{end}.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            self._historical_prices = df["price_per_kwh"].values
            return

        if not GRIDSTATUS_AVAILABLE:
            print("gridstatus not available; falling back to synthetic prices.")
            self.model_type = "synthetic"
            return

        try:
            self._historical_prices = self._download_prices(
                iso_name, node, start, end, cache_file
            )
        except Exception as e:
            print(f"Failed to load historical prices: {e}. Falling back to synthetic.")
            self.model_type = "synthetic"

    def _download_prices(
        self,
        iso_name: str,
        node: Optional[str],
        start: str,
        end: str,
        cache_file: Path,
    ) -> np.ndarray:
        """Download prices from gridstatus API and cache locally.

        Args:
            iso_name: ISO name ('CAISO' or 'ERCOT').
            node: Pricing node/hub name.
            start: Start date string (YYYY-MM-DD).
            end: End date string (YYYY-MM-DD).
            cache_file: Path to save cached data.

        Returns:
            Array of hourly prices in $/kWh.
        """
        iso_cls = getattr(gridstatus, iso_name, None)
        if iso_cls is None:
            raise ValueError(f"Unknown ISO: {iso_name}")

        iso = iso_cls()
        df = iso.get_lmp(
            start=start,
            end=end,
            market="DAY_AHEAD_HOURLY",
            locations=node if node else "ALL",
        )

        # Filter to single node if needed
        if node and "Location" in df.columns:
            df = df[df["Location"] == node]

        # Convert $/MWh to $/kWh
        price_col = "LMP" if "LMP" in df.columns else df.columns[-1]
        df = df.sort_values("Time" if "Time" in df.columns else df.columns[0])
        df["price_per_kwh"] = df[price_col] / 1000.0

        # Resample to hourly if needed
        if "Time" in df.columns:
            df = df.set_index("Time")
        df = df[["price_per_kwh"]].resample("h").mean().dropna()

        # Cache
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_file)

        return df["price_per_kwh"].values

    def load_price_array(self, prices: np.ndarray) -> None:
        """Directly load a price array for historical replay.

        Useful for testing or when data is pre-loaded.

        Args:
            prices: Array of hourly prices in $/kWh.
        """
        self._historical_prices = np.asarray(prices, dtype=float)
        self.model_type = "historical"

    def _get_historical_price(self, timestep: int) -> float:
        """Get price from the loaded historical data array.

        Args:
            timestep: Current timestep (hour index).

        Returns:
            Historical wholesale price in $/kWh.
        """
        idx = self._historical_start_idx + timestep
        if idx < 0 or idx >= len(self._historical_prices):
            # Wrap around if beyond data range
            idx = idx % len(self._historical_prices)

        price = float(self._historical_prices[idx])
        price = max(0.02, min(price, 1.0))
        self._price_history.append(price)
        return price

    def _get_historical_forecast(
        self, timestep: int, horizon: int
    ) -> np.ndarray:
        """Forecast using moving average of recent historical prices.

        Uses a simple approach: moving average of last 24 same-hour prices
        as baseline, blended with known next-hour prices (with decay).

        Args:
            timestep: Current timestep.
            horizon: Number of future steps.

        Returns:
            Array of forecasted prices.
        """
        forecasts = []
        for h in range(horizon):
            future_idx = self._historical_start_idx + timestep + h + 1
            if future_idx < len(self._historical_prices):
                # Use actual future price (naive perfect-info baseline)
                price = float(self._historical_prices[future_idx])
            else:
                # Fall back to recent average
                recent_start = max(0, self._historical_start_idx + timestep - 24)
                recent_end = self._historical_start_idx + timestep
                if recent_end > 0 and recent_start < len(self._historical_prices):
                    recent = self._historical_prices[recent_start:min(recent_end, len(self._historical_prices))]
                    price = float(recent.mean()) if len(recent) > 0 else self.base_price
                else:
                    price = self.base_price
            forecasts.append(max(0.02, min(price, 1.0)))

        return np.array(forecasts)
