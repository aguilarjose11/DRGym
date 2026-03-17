"""Tests for environment components."""

import numpy as np
import pytest

import sys
sys.path.insert(0, 'src')

from risk_aware_grid.components.building_sim import BuildingSimulator
from risk_aware_grid.components.market_model import MarketModel
from risk_aware_grid.components.customer_response import (
    CustomerResponseModel,
    HeterogeneousCustomerModel,
)
from risk_aware_grid.components.grid_stress import GridStressCalculator
from risk_aware_grid.components.op_savings import OperationalSavingsGenerator
from risk_aware_grid.components.reward import RewardComputer


class TestBuildingSimulator:
    """Tests for BuildingSimulator component."""

    @pytest.fixture
    def simulator(self):
        """Create simulator instance."""
        return BuildingSimulator(num_buildings=5, use_citylearn=False)

    def test_initialization(self, simulator):
        """Test simulator initializes correctly."""
        assert simulator.num_buildings == 5

    def test_reset(self, simulator):
        """Test reset returns valid state."""
        state = simulator.reset(seed=42)
        assert state.aggregate_demand >= 0
        assert len(state.individual_demands) == 5
        assert all(d >= 0 for d in state.individual_demands)

    def test_step(self, simulator):
        """Test step advances simulation."""
        simulator.reset()
        state = simulator.step(1)
        assert state is not None
        assert state.aggregate_demand >= 0

    def test_baseline_consumption(self, simulator):
        """Test baseline consumption is positive."""
        simulator.reset()
        baseline = simulator.get_baseline_consumption()
        assert len(baseline) == 5
        assert all(b >= 0 for b in baseline)

    def test_temperature_reasonable(self, simulator):
        """Test temperature is in reasonable range."""
        simulator.reset()
        for timestep in range(48):
            simulator.step(timestep)
            temp = simulator.get_temperature()
            assert -30 < temp < 50  # Celsius


class TestMarketModel:
    """Tests for MarketModel component."""

    @pytest.fixture
    def model(self):
        """Create market model instance."""
        return MarketModel(model_type='synthetic')

    def test_initialization(self, model):
        """Test model initializes correctly."""
        assert model.model_type == 'synthetic'

    def test_price_positive(self, model):
        """Test prices are positive."""
        model.reset(seed=42)
        for timestep in range(24):
            price = model.get_current_price(timestep)
            assert price > 0

    def test_price_reasonable_range(self, model):
        """Test prices are in reasonable range."""
        model.reset(seed=42)
        for timestep in range(24):
            price = model.get_current_price(timestep)
            assert 0.01 < price < 1.0  # $/kWh

    def test_price_forecast(self, model):
        """Test price forecast returns correct length."""
        model.reset()
        forecast = model.get_price_forecast(timestep=12, horizon=4)
        assert len(forecast) == 4
        assert all(f > 0 for f in forecast)

    def test_tou_pattern(self, model):
        """Test time-of-use pricing pattern."""
        model.reset(seed=42)
        # Get prices at different times
        off_peak_price = model._get_tou_price(3)  # 3am
        peak_price = model._get_tou_price(18)      # 6pm
        # Peak should be higher than off-peak
        assert peak_price > off_peak_price

    def test_forecast_includes_ar_projection(self):
        """Test forecast includes decaying AR state projection."""
        model = MarketModel(ar_coefficient=0.9, noise_std=0.0)
        model.reset(seed=42)
        # Set a known AR state
        model._ar_state = 0.1
        forecast = model.get_price_forecast(timestep=12, horizon=4)
        # Each forecast should include rho^(h+1) * ar_state on top of TOU
        for h in range(4):
            future_hour = (12 + h + 1) % 24
            tou = model._get_tou_price(future_hour)
            expected_ar = (0.9 ** (h + 1)) * 0.1
            assert forecast[h] == pytest.approx(
                max(0.02, min(tou + expected_ar, 1.0)), rel=1e-5
            )

    def test_forecast_closer_to_actual_than_pure_tou(self):
        """Test AR-aware forecast is closer to actual price than pure TOU."""
        model = MarketModel(ar_coefficient=0.9, spike_probability=0.0)
        model.reset(seed=42)
        # Generate a price to establish AR state
        model.get_current_price(12)
        # Get forecast for next step
        forecast = model.get_price_forecast(12, horizon=1)
        # Get actual next price
        actual = model.get_current_price(13)
        # Pure TOU for next hour
        tou_only = model._get_tou_price(13)
        # Forecast should be closer to actual than pure TOU
        forecast_error = abs(forecast[0] - actual)
        tou_error = abs(tou_only - actual)
        assert forecast_error <= tou_error + 0.01  # Allow small tolerance

    def test_forecast_is_deterministic(self):
        """Test forecast doesn't use RNG (calling twice gives same result)."""
        model = MarketModel()
        model.reset(seed=42)
        model._ar_state = 0.05
        f1 = model.get_price_forecast(timestep=10, horizon=4)
        f2 = model.get_price_forecast(timestep=10, horizon=4)
        np.testing.assert_array_equal(f1, f2)

    def test_historical_mode_with_preloaded_array(self):
        """Test historical replay with a pre-loaded price array."""
        # Create a known price pattern
        prices = np.array([0.05 + 0.01 * i for i in range(48)])  # 48 hours
        model = MarketModel()
        model.load_price_array(prices)
        assert model.model_type == "historical"

        model.reset(seed=42)
        for t in range(24):
            price = model.get_current_price(t)
            assert price == pytest.approx(prices[t], rel=1e-5)

    def test_historical_forecast_returns_future_prices(self):
        """Test historical forecast uses known future prices."""
        prices = np.array([0.05 + 0.005 * i for i in range(48)])
        model = MarketModel()
        model.load_price_array(prices)
        model.reset(seed=42)

        forecast = model.get_price_forecast(timestep=10, horizon=4)
        assert len(forecast) == 4
        # Should return prices at indices 11, 12, 13, 14
        for h in range(4):
            assert forecast[h] == pytest.approx(prices[11 + h], rel=1e-5)

    def test_historical_price_clamped(self):
        """Test historical prices are clamped to valid range."""
        prices = np.array([0.001, 2.0, 0.10])  # Below min, above max, normal
        model = MarketModel()
        model.load_price_array(prices)
        model.reset(seed=42)

        p0 = model.get_current_price(0)
        assert p0 >= 0.02  # Clamped to minimum

        p1 = model.get_current_price(1)
        assert p1 <= 1.0  # Clamped to maximum


class TestCustomerResponseModel:
    """Tests for CustomerResponseModel component."""

    @pytest.fixture
    def model(self):
        """Create customer response model instance."""
        return CustomerResponseModel(
            acceptance_prob=0.7,
            reduction_mean=0.15,
            reduction_std=0.05
        )

    def test_initialization(self, model):
        """Test model initializes correctly."""
        assert model.base_acceptance_prob == 0.7
        assert model.reduction_mean == 0.15

    def test_response_shape(self, model):
        """Test response returns correct shapes."""
        baseline = np.array([10.0, 15.0, 12.0, 8.0, 11.0])
        accepted, reductions = model.compute_response(
            credit_offered=0.05,
            baseline_demand=baseline,
            num_customers=5
        )
        assert len(accepted) == 5
        assert len(reductions) == 5

    def test_reductions_bounded(self, model):
        """Test reductions don't exceed baseline."""
        baseline = np.array([10.0, 15.0, 12.0, 8.0, 11.0])
        for _ in range(100):  # Test multiple samples
            accepted, reductions = model.compute_response(
                credit_offered=0.05,
                baseline_demand=baseline,
                num_customers=5
            )
            assert all(r >= 0 for r in reductions)
            assert all(r <= b for r, b in zip(reductions, baseline))

    def test_zero_credit_response(self, model):
        """Test response with zero credit."""
        baseline = np.array([10.0, 15.0, 12.0, 8.0, 11.0])
        model.reset(seed=42)
        accepted, reductions = model.compute_response(
            credit_offered=0.0,
            baseline_demand=baseline,
            num_customers=5
        )
        # Should still have some acceptance (based on model parameters)
        assert reductions.sum() >= 0


class TestGridStressCalculator:
    """Tests for GridStressCalculator component."""

    @pytest.fixture
    def calculator(self):
        """Create calculator instance."""
        return GridStressCalculator(
            demand_threshold=100.0,
            price_threshold=0.20
        )

    def test_initialization(self, calculator):
        """Test calculator initializes correctly."""
        assert calculator.demand_threshold == 100.0
        assert calculator.price_threshold == 0.20

    def test_stress_output_keys(self, calculator):
        """Test stress output contains required keys."""
        stress = calculator.compute_stress(
            aggregate_demand=80.0,
            wholesale_price=0.15,
            temperature=25.0
        )
        required_keys = ['demand_stress', 'price_stress', 'thermal_stress', 'overall_stress']
        for key in required_keys:
            assert key in stress

    def test_stress_normalized(self, calculator):
        """Test stress values are in [0, 1]."""
        # Test various conditions
        conditions = [
            (50.0, 0.10, 20.0),   # Low stress
            (150.0, 0.30, 40.0),  # High stress
            (100.0, 0.20, 25.0),  # Threshold
        ]
        for demand, price, temp in conditions:
            stress = calculator.compute_stress(demand, price, temp)
            for key in ['demand_stress', 'price_stress', 'thermal_stress', 'overall_stress']:
                assert 0 <= stress[key] <= 1, f"{key} = {stress[key]} out of bounds"

    def test_high_demand_high_stress(self, calculator):
        """Test high demand leads to high demand stress."""
        low_stress = calculator.compute_stress(50.0, 0.10, 20.0)
        high_stress = calculator.compute_stress(200.0, 0.10, 20.0)
        assert high_stress['demand_stress'] > low_stress['demand_stress']


class TestOperationalSavingsGenerator:
    """Tests for OperationalSavingsGenerator component."""

    @pytest.fixture
    def generator(self):
        """Create generator instance."""
        return OperationalSavingsGenerator(
            base_daily_budget=100.0,
            variability=0.2
        )

    def test_initialization(self, generator):
        """Test generator initializes correctly."""
        assert generator.base_daily_budget == 100.0

    def test_budget_positive(self, generator):
        """Test daily budget is positive."""
        generator.reset(seed=42)
        for day in range(30):
            budget = generator.get_daily_budget(day)
            assert budget > 0

    def test_budget_reasonable(self, generator):
        """Test budget is in reasonable range."""
        generator.reset(seed=42)
        budgets = [generator.get_daily_budget(day) for day in range(365)]
        mean_budget = np.mean(budgets)
        # Mean should be close to base
        assert 0.5 * generator.base_daily_budget < mean_budget < 1.5 * generator.base_daily_budget

    def test_update_budget(self, generator):
        """Test budget update decreases correctly."""
        updated = generator.update_budget(
            current_budget=100.0,
            credits_issued=25.0,
            timestep=5
        )
        assert updated == 75.0


class TestRewardComputer:
    """Tests for RewardComputer component."""

    @pytest.fixture
    def computer(self):
        """Create reward computer instance."""
        return RewardComputer(
            alpha_revenue=0.3,
            alpha_welfare=0.5,
            alpha_stress=0.2,
            cvar_alpha=0.95
        )

    def test_initialization(self, computer):
        """Test computer initializes correctly."""
        assert computer.cvar_alpha == 0.95

    def test_step_reward_computation(self, computer):
        """Test step reward is computed."""
        reward = computer.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=50.0,
            actual_consumption=np.array([10.0, 12.0, 8.0, 11.0, 9.0]),
            actual_reductions=np.array([1.0, 1.5, 0.8, 1.2, 1.0]),
            grid_stress=0.5,
            retail_price=0.15
        )
        assert isinstance(reward, float)

    def test_cvar_computation(self, computer):
        """Test CVaR is computed correctly."""
        # Add some bill history
        for _ in range(24):
            computer.compute_step_reward(
                wholesale_price=0.10,
                credit_issued=0.05,
                aggregate_demand=50.0,
                actual_consumption=np.array([10.0, 12.0, 8.0, 11.0, 9.0]),
                actual_reductions=np.array([1.0, 1.5, 0.8, 1.2, 1.0]),
                grid_stress=0.5,
                retail_price=0.15
            )

        cvar = computer.compute_episode_cvar()
        assert cvar > 0  # Bills should be positive

    def test_episode_reset(self, computer):
        """Test episode reset clears history."""
        # Add some history
        computer.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=50.0,
            actual_consumption=np.array([10.0]),
            actual_reductions=np.array([1.0]),
            grid_stress=0.5,
            retail_price=0.15
        )
        assert len(computer.bill_history) > 0

        # Reset
        computer.reset_episode()
        assert len(computer.bill_history) == 0

    def test_incremental_cvar_first_step(self):
        """Test _compute_incremental_cvar returns non-negative at first step."""
        rc = RewardComputer(num_buildings=5, cvar_weight=0.3)
        # First step: compute reward (which internally calls _compute_incremental_cvar)
        rc.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=50.0,
            actual_consumption=np.array([10.0, 12.0, 8.0, 11.0, 9.0]),
            actual_reductions=np.array([1.0, 1.5, 0.8, 1.2, 1.0]),
            grid_stress=0.5,
            retail_price=0.15,
        )
        # After first step, prev_cvar should be set
        assert rc._prev_cvar >= 0.0

    def test_incremental_cvar_grows_with_uneven_bills(self):
        """Test that incremental CVaR grows when bills become uneven."""
        rc = RewardComputer(num_buildings=5, cvar_weight=0.3)
        # Step 1: equal consumption
        rc.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=50.0,
            actual_consumption=np.array([10.0, 10.0, 10.0, 10.0, 10.0]),
            actual_reductions=np.zeros(5),
            grid_stress=0.0,
            retail_price=0.15,
        )
        cvar_after_equal = rc._prev_cvar

        # Step 2: very uneven consumption (one customer much higher)
        rc.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=90.0,
            actual_consumption=np.array([50.0, 10.0, 10.0, 10.0, 10.0]),
            actual_reductions=np.zeros(5),
            grid_stress=0.0,
            retail_price=0.15,
        )
        cvar_after_uneven = rc._prev_cvar

        # CVaR should increase with uneven bills
        assert cvar_after_uneven > cvar_after_equal

    def test_reward_scale_invariance(self):
        """Test rewards are approximately equal for proportionally scaled inputs.

        5 buildings with per-building demand X should give similar reward
        as 50 buildings with per-building demand X (10x more total demand,
        10x more buildings).
        """
        # Small neighborhood: 5 buildings
        rc_small = RewardComputer(num_buildings=5)
        per_building_consumption = np.array([10.0, 12.0, 8.0, 11.0, 9.0])
        per_building_reductions = np.array([1.0, 1.5, 0.8, 1.2, 1.0])
        r_small = rc_small.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=per_building_consumption.sum(),
            actual_consumption=per_building_consumption,
            actual_reductions=per_building_reductions,
            grid_stress=0.5,
            retail_price=0.15,
        )

        # Large neighborhood: 50 buildings (same per-building profile, repeated 10x)
        rc_large = RewardComputer(num_buildings=50)
        consumption_large = np.tile(per_building_consumption, 10)
        reductions_large = np.tile(per_building_reductions, 10)
        r_large = rc_large.compute_step_reward(
            wholesale_price=0.10,
            credit_issued=0.05,
            aggregate_demand=consumption_large.sum(),
            actual_consumption=consumption_large,
            actual_reductions=reductions_large,
            grid_stress=0.5,
            retail_price=0.15,
        )

        # Rewards should be approximately equal (per-building normalized)
        assert r_small == pytest.approx(r_large, rel=0.01)


class TestRegimeSwitchingSpikes:
    """Tests for regime-switching price spike model."""

    def test_spike_storms_last_multiple_hours(self):
        """Test regime-switching storms last > 1 hour on average."""
        model = MarketModel(
            spike_model="regime_switching",
            spike_entry_base=0.3,  # High entry prob for testing
            spike_exit_prob=0.15,
            price_ceiling=9.5,
        )
        model.reset(seed=42)

        storm_lengths = []
        current_storm_len = 0
        for t in range(1000):
            price = model.get_current_price(t)
            if model._regime == "spike_storm":
                current_storm_len += 1
            else:
                if current_storm_len > 0:
                    storm_lengths.append(current_storm_len)
                    current_storm_len = 0

        if current_storm_len > 0:
            storm_lengths.append(current_storm_len)

        assert len(storm_lengths) > 0, "No storms observed"
        avg_storm_length = np.mean(storm_lengths)
        assert avg_storm_length > 1.0, f"Avg storm length {avg_storm_length} <= 1"

    def test_spike_probability_increases_with_extreme_temp(self):
        """Test spike entry probability increases with extreme temperature."""
        # Run many timesteps with extreme vs normal temp
        storms_extreme = 0
        storms_normal = 0
        n_trials = 2000

        for trial in range(n_trials):
            model = MarketModel(
                spike_model="regime_switching",
                spike_entry_base=0.005,
                temp_spike_boost=0.03,
            )
            model.reset(seed=trial)
            model.get_current_price(0, temperature=45.0)  # Extreme
            if model._regime == "spike_storm":
                storms_extreme += 1

            model2 = MarketModel(
                spike_model="regime_switching",
                spike_entry_base=0.005,
                temp_spike_boost=0.03,
            )
            model2.reset(seed=trial)
            model2.get_current_price(0, temperature=22.0)  # Normal
            if model2._regime == "spike_storm":
                storms_normal += 1

        # Extreme temp should trigger more storms
        assert storms_extreme > storms_normal

    def test_prices_can_exceed_one_dollar(self):
        """Test prices can exceed $1.00 with regime-switching."""
        model = MarketModel(
            spike_model="regime_switching",
            spike_entry_base=0.5,  # Very high for testing
            spike_mean_log=1.0,
            spike_std_log=0.5,
            price_ceiling=9.5,
        )
        model.reset(seed=42)

        max_price = 0.0
        for t in range(200):
            price = model.get_current_price(t)
            max_price = max(max_price, price)

        assert max_price > 1.0, f"Max price {max_price} did not exceed $1.00"

    def test_bernoulli_backward_compat(self):
        """Test spike_model='bernoulli' uses legacy behavior."""
        model = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.01,
            spike_magnitude_range=(0.3, 0.6),
        )
        model.reset(seed=42)

        # Should not have regime attribute used
        prices = [model.get_current_price(t) for t in range(24)]
        assert all(0.02 <= p <= 9.5 for p in prices)
        # Regime should stay normal since bernoulli doesn't switch
        assert model._regime == "normal"

    def test_price_ceiling_enforced(self):
        """Test price ceiling is enforced."""
        model = MarketModel(
            spike_model="regime_switching",
            spike_entry_base=1.0,  # Always spike
            spike_mean_log=5.0,  # Very high spikes
            spike_std_log=0.1,
            price_ceiling=9.5,
        )
        model.reset(seed=42)

        for t in range(50):
            price = model.get_current_price(t)
            assert price <= 9.5, f"Price {price} exceeded ceiling"


class TestHeterogeneousCustomerModel:
    """Tests for HeterogeneousCustomerModel."""

    @pytest.fixture
    def model(self):
        """Create heterogeneous customer model."""
        return HeterogeneousCustomerModel(
            num_customers=100,
            seed=42,
        )

    def test_different_types_produce_different_acceptance(self, model):
        """Test different customer types have different acceptance rates."""
        baseline = np.full(100, 10.0)

        # Run many trials and track acceptance by type
        type_acceptance = {t: [] for t in model.TYPE_PARAMS}
        n_trials = 200
        for trial in range(n_trials):
            model.reset(seed=trial)
            accepted, _ = model.compute_response(
                credit_offered=0.05,
                baseline_demand=baseline,
                num_customers=100,
            )
            for i, ctype in enumerate(model._customer_types):
                type_acceptance[ctype].append(accepted[i])

        # Compute acceptance rates per type
        rates = {t: np.mean(v) for t, v in type_acceptance.items() if len(v) > 0}

        # Price-sensitive and eco-conscious should have higher acceptance
        # than reluctant
        if "price_sensitive" in rates and "reluctant" in rates:
            assert rates["price_sensitive"] > rates["reluctant"]

    def test_fatigue_reduces_acceptance(self):
        """Test consecutive activations reduce acceptance through fatigue."""
        model = HeterogeneousCustomerModel(
            num_customers=50,
            fatigue_rate=0.2,
            min_fatigue_factor=0.3,
            seed=42,
        )
        baseline = np.full(50, 10.0)

        # Run several consecutive high-credit steps
        accepted_counts = []
        for _ in range(10):
            accepted, _ = model.compute_response(
                credit_offered=0.10,
                baseline_demand=baseline,
                num_customers=50,
            )
            accepted_counts.append(int(accepted.sum()))

        # Acceptance should generally decrease over consecutive activations
        # Compare first 3 vs last 3
        assert np.mean(accepted_counts[:3]) > np.mean(accepted_counts[-3:])

    def test_fatigue_recovery(self):
        """Test consecutive_activations resets when customer doesn't accept."""
        model = HeterogeneousCustomerModel(
            num_customers=5,
            fatigue_rate=0.5,
            seed=42,
        )
        baseline = np.full(5, 10.0)

        # Several activations to build fatigue
        for _ in range(5):
            model.compute_response(0.10, baseline, 5)

        # Some customers should have high consecutive_activations
        assert model._consecutive_activations.max() > 0

        # Issue zero credit (most won't accept) to trigger reset
        for _ in range(5):
            model.compute_response(0.0, baseline, 5)

        # Customers that didn't accept should have reset activations
        # At least some should be back to 0
        assert (model._consecutive_activations == 0).any()

    def test_customer_types_assigned(self):
        """Test all customers get assigned a valid type."""
        model = HeterogeneousCustomerModel(num_customers=20, seed=42)
        types = model.get_customer_types()
        assert len(types) == 20
        valid_types = set(model.TYPE_PARAMS.keys())
        for t in types:
            assert t in valid_types


class TestTemperatureDemandCoupling:
    """Tests for temperature-demand coupling in synthetic building loads."""

    def test_demand_higher_at_40c_than_22c(self):
        """Test demand at 40C > demand at 22C due to cooling."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False)
        sim.reset(seed=42)

        # Run at hour 14 (afternoon) to get consistent time-of-day
        # Set timestep to summer day at 40C vs spring day at 22C
        # Summer: day ~172 (June 21), hour 14 → timestep ~4142
        summer_ts = 172 * 24 + 14  # Peak summer
        sim._current_timestep = summer_ts
        sim._generate_synthetic_demands(14)
        demand_hot = sim._current_demands.sum()
        temp_hot = sim._temperature

        # Spring: day ~80 (Mar 21), hour 14 → should be ~22C
        spring_ts = 80 * 24 + 14
        sim._current_timestep = spring_ts
        sim._generate_synthetic_demands(14)
        demand_mild = sim._current_demands.sum()
        temp_mild = sim._temperature

        # Hot temperature should give higher demand (cooling)
        assert temp_hot > temp_mild, f"Expected hot ({temp_hot}) > mild ({temp_mild})"
        assert demand_hot > demand_mild, (
            f"Expected demand at {temp_hot:.1f}C ({demand_hot:.1f}) > "
            f"demand at {temp_mild:.1f}C ({demand_mild:.1f})"
        )

    def test_demand_higher_at_cold_than_mild(self):
        """Test demand at cold temperatures > demand at mild due to heating."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False)
        sim.reset(seed=42)

        # Winter: day ~355 (Dec 21), early morning hour 5
        winter_ts = 355 * 24 + 5
        sim._current_timestep = winter_ts
        sim._generate_synthetic_demands(5)
        demand_cold = sim._current_demands.sum()
        temp_cold = sim._temperature

        # Spring: day ~120 (Apr 30), same hour
        spring_ts = 120 * 24 + 5
        sim._current_timestep = spring_ts
        sim._generate_synthetic_demands(5)
        demand_spring = sim._current_demands.sum()
        temp_spring = sim._temperature

        assert temp_cold < temp_spring, f"Expected cold ({temp_cold}) < spring ({temp_spring})"
        assert demand_cold > demand_spring, (
            f"Expected cold demand ({demand_cold:.1f}) > spring demand ({demand_spring:.1f})"
        )


class TestDemandFeedback:
    """Tests for BuildingSimulator demand-persistence feedback (Delta feature)."""

    def test_reduction_lowers_next_demand(self):
        """apply_demand_reduction should decrease demand relative to raw baseline at same step."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False, verbose=0)
        sim.reset(seed=42)
        sim.step(0)

        # Apply a 20% reduction across all buildings
        reductions = sim.get_baseline_consumption() * 0.20
        sim.apply_demand_reduction(reductions, decay_rate=0.8)
        sim.step(1)

        # At the same timestep, multiplier-adjusted demand must be less than raw baseline
        raw_demand = sim.get_baseline_consumption().sum()
        adjusted_demand = sim.get_current_aggregate_demand()
        assert adjusted_demand < raw_demand * 0.99, (
            f"Expected adjusted demand ({adjusted_demand:.3f}) < raw baseline ({raw_demand:.3f})"
        )

    def test_multipliers_reset_to_one(self):
        """reset() must restore _demand_multipliers to all-ones."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False, verbose=0)
        sim.reset(seed=42)
        sim.step(0)
        reductions = sim.get_baseline_consumption() * 0.30
        sim.apply_demand_reduction(reductions, decay_rate=0.5)
        assert np.any(sim._demand_multipliers < 0.99), "Multipliers should be < 1 after reduction"

        sim.reset(seed=42)
        assert np.allclose(sim._demand_multipliers, 1.0), (
            "Multipliers should be restored to 1.0 after reset"
        )

    def test_decay_rate_one_is_noop(self):
        """decay_rate=1.0 must not change aggregate demand (backward-compatible)."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False, verbose=0)
        sim.reset(seed=42)
        sim.step(0)
        before = sim.get_current_aggregate_demand()
        reductions = sim.get_baseline_consumption() * 0.20
        sim.apply_demand_reduction(reductions, decay_rate=1.0)
        after = sim.get_current_aggregate_demand()
        assert np.isclose(before, after), (
            f"decay_rate=1.0 should be a no-op: before={before:.3f}, after={after:.3f}"
        )

    def test_baseline_consumption_unaffected(self):
        """get_baseline_consumption() must not be affected by multipliers."""
        sim = BuildingSimulator(num_buildings=5, use_citylearn=False, verbose=0)
        sim.reset(seed=42)
        sim.step(0)
        baseline_before = sim.get_baseline_consumption().copy()
        reductions = baseline_before * 0.20
        sim.apply_demand_reduction(reductions, decay_rate=0.5)
        baseline_after = sim.get_baseline_consumption()
        assert np.allclose(baseline_before, baseline_after), (
            "get_baseline_consumption() should not be affected by demand multipliers"
        )


class TestHeteroscedasticNoise:
    """Tests for hour-of-day AR(1) noise scaling (Delta feature)."""

    def test_peak_hour_higher_variance_than_offpeak(self):
        """Price variance at peak hours should exceed off-peak variance."""
        model_het = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.0,  # No spikes — isolate noise
            heteroscedastic_noise=True,
            price_elasticity_coeff=0.0,
            noise_std=0.02,
        )
        model_het.reset(seed=0)

        # Collect AR residuals at off-peak hours (3 AM) vs peak (7 PM)
        offpeak_prices, peak_prices = [], []
        for i in range(2000):
            model_het.reset(seed=i)
            offpeak_prices.append(model_het.get_current_price(3))   # 3 AM
            model_het.reset(seed=i)
            peak_prices.append(model_het.get_current_price(19))     # 7 PM

        assert np.std(peak_prices) > np.std(offpeak_prices) * 1.2, (
            "Peak hour price std should be substantially higher than off-peak"
        )

    def test_heteroscedastic_false_restores_uniform_variance(self):
        """heteroscedastic_noise=False should produce same variance at all hours."""
        model_flat = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.0,
            heteroscedastic_noise=False,
            price_elasticity_coeff=0.0,
            noise_std=0.02,
        )
        samples_3am, samples_7pm = [], []
        for i in range(1000):
            model_flat.reset(seed=i)
            samples_3am.append(model_flat.get_current_price(3))
            model_flat.reset(seed=i)
            samples_7pm.append(model_flat.get_current_price(19))

        # With flat noise, variances should be similar (within 20%)
        ratio = np.std(samples_7pm) / max(np.std(samples_3am), 1e-9)
        assert 0.8 < ratio < 1.2, (
            f"Without heteroscedastic noise, hour variances should be similar: ratio={ratio:.2f}"
        )


class TestPriceElasticity:
    """Tests for price-demand elasticity feedback (Delta feature)."""

    def test_demand_reduction_lowers_future_price(self):
        """apply_demand_feedback should reduce subsequent price relative to no-feedback."""
        model_elastic = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.0,
            heteroscedastic_noise=False,
            price_elasticity_coeff=0.01,  # Exaggerated for test visibility
            elasticity_ewma_decay=0.0,    # Instant full feedback
        )
        model_baseline = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.0,
            heteroscedastic_noise=False,
            price_elasticity_coeff=0.0,
        )

        model_elastic.reset(seed=42)
        model_baseline.reset(seed=42)

        # Feed a large reduction (100 kWh) into the elastic model
        model_elastic.apply_demand_feedback(100.0)

        price_elastic = model_elastic.get_current_price(12)
        price_baseline = model_baseline.get_current_price(12)

        assert price_elastic < price_baseline, (
            f"Elastic price ({price_elastic:.4f}) should be lower than baseline ({price_baseline:.4f})"
        )

    def test_zero_elasticity_is_noop(self):
        """price_elasticity_coeff=0.0 should leave price unchanged."""
        model = MarketModel(
            spike_model="bernoulli",
            spike_probability=0.0,
            price_elasticity_coeff=0.0,
        )
        model.reset(seed=42)
        price_before = model.get_current_price(12)
        model.reset(seed=42)
        model.apply_demand_feedback(500.0)  # Large reduction
        price_after = model.get_current_price(12)
        assert np.isclose(price_before, price_after), (
            "Zero elasticity coefficient should not affect price"
        )

    def test_reduction_ewma_resets(self):
        """reset() must restore _reduction_ewma to 0.0."""
        model = MarketModel(price_elasticity_coeff=0.001)
        model.reset(seed=42)
        model.apply_demand_feedback(200.0)
        assert model._reduction_ewma > 0.0, "EWMA should be non-zero after feedback"
        model.reset(seed=42)
        assert model._reduction_ewma == 0.0, "_reduction_ewma should be 0 after reset"
