# DR-Gym: A Gymnasium Environment for Demand Response in Electricity Markets

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-compatible-green.svg)](https://gymnasium.farama.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![DRGym Visual Overview of Simulator Package](DRGym_overview.png)

DR-Gym is a Gymnasium-compatible reinforcement learning environment for **dynamic credit allocation** in electricity markets. An RL agent acts as an economic aggregator issuing hourly electricity bill credits to protect consumers from price spikes while optimizing Conditional Value-at-Risk (CVaR) objectives.

## Overview

DR-Gym enables training and evaluating RL agents that balance consumer welfare, provider revenue, and grid stability. The environment provides:

- **Risk-aware objectives**: CVaR-based reward computation for tail risk management
- **Realistic market dynamics**: Regime-switching price spikes, heteroscedastic AR(1) noise, and TOU patterns calibrated to ERCOT data
- **Heterogeneous consumers**: Four consumer types with fatigue-based acceptance dynamics
- **CityLearn integration**: Realistic building energy profiles from NREL ResStock data
- **Modular design**: Configurable components for research flexibility

### Agent Role

| Aspect | Description |
|--------|-------------|
| **Agent** | Economic aggregator (not a physical grid operator) |
| **Action** | Credit rate offered to consumers ($/kWh) in `[0, c_max]` |
| **Goal** | Minimize consumer bill CVaR while maintaining provider profitability |
| **Challenge** | Allocate a finite daily budget across hours, targeting high-price/high-stress periods |

## Quick Start

### Installation

```bash
# Create and activate the conda environment
mamba env create -f environment.yml
mamba activate dr-gym

# Install the package in development mode
pip install -e .

# CityLearn is optional (BuildingSimulator falls back to a synthetic demand
# profile without it). It's deliberately not installed by the steps above:
# CityLearn's own dependency list includes an unpinned torch/torchvision, and
# a plain `pip install CityLearn` will silently reinstall a fresh torch from
# PyPI in-place, wiping out environment.yml's pinned pytorch build. Install it
# like this instead:
pip install --no-deps "CityLearn>=2.1.0"
pip install doe-xstock NREL-PySAM openstudio scikit-learn simplejson
```

### Basic Usage

```python
from risk_aware_grid.env import DemandResponseEnv

# Create environment
env = DemandResponseEnv(config={'num_buildings': 5, 'verbose': 0})

# Run one episode (24 hours)
obs, info = env.reset(seed=42)
for _ in range(24):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated:
        print(f"Episode CVaR: {info['episode_cvar']:.4f}")
        break
```

### Training with Stable-Baselines3

```python
from stable_baselines3 import PPO
from risk_aware_grid.env import DemandResponseEnv

env = DemandResponseEnv(config={'num_buildings': 50, 'verbose': 0,
                                'random_start': False})
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=200_000)
```

## Repository Structure

```
DR-Gym/
├── src/risk_aware_grid/          # Main package
│   ├── env.py                    # DemandResponseEnv (Gymnasium environment)
│   ├── components/               # Core simulation components
│   │   ├── building_sim.py       # CityLearn wrapper for building energy
│   │   ├── market_model.py       # Wholesale electricity price generation
│   │   ├── customer_response.py  # Consumer acceptance / demand reduction
│   │   ├── grid_stress.py        # Grid stress indicators
│   │   ├── op_savings.py         # Operational savings budget
│   │   └── reward.py             # Multi-objective reward + CVaR
│   ├── baselines/                # Baseline policies for comparison
│   ├── algorithms/               # Risk-aware RL algorithms (CVaR-PPO, WCSAC)
│   └── wrappers/                 # Adversarial stress-scenario wrappers
├── configs/                      # YAML configuration files
├── examples/                     # Usage examples
│   ├── random_agent.py           # Simple random agent demo
│   ├── train_ppo.py              # PPO training example
│   └── evaluate_baselines.py     # Baseline policy evaluation
├── notebooks/
│   ├── experiment_utils.py       # Shared evaluation / statistical utilities
│   └── plot_style.py             # Publication-quality matplotlib style
├── scripts/
│   └── generate_rlc_figures.py   # Reproduces all paper figures
├── tests/                        # Test suite (125+ tests)
├── figures/                      # Output directory for generated figures
└── data/                         # Data directory (CityLearn building data)
```

## Environment Details

### Observation Space (32 dimensions, hourly mode)

| Index | Feature | Description |
|-------|---------|-------------|
| 0 | Hour | Current hour (0–23) |
| 1 | Day of week | Monday=0, Sunday=6 |
| 2 | Aggregate demand | Total neighborhood load (kWh) |
| 3 | Wholesale price | Current market price ($/kWh) |
| 4–7 | Price forecast | Next 4 hours ($/kWh) |
| 8 | Temperature | Ambient temperature (°C) |
| 9–12 | Stress indicators | Demand, price, thermal, overall [0,1] |
| 13 | Available budget | Remaining daily budget ($) |
| 14 | Last credit | Credit issued at previous step ($/kWh) |
| 15–24 | Building loads | Individual building demands (kWh) |
| 25–29 | Demand history | Last 5 timesteps (kWh) |
| 30 | Cumulative credits | Total credits issued today ($) |
| 31 | Day within episode | 0-indexed day counter |

### Action Space

- **Type**: Continuous `Box(0, c_max, shape=(1,))`
- **Default `c_max`**: `0.10` $/kWh
- **Meaning**: Credit rate offered to all consumers this hour

### Reward Function

```
r_t = α_revenue · Revenue - α_welfare · ConsumerCost - α_stress · GridStress
```

At episode end a CVaR penalty is applied:

```
CVaR_α = E[Bill | Bill ≥ VaR_α]   (mean of worst consumer bills)
```

Default weights: `α_revenue=0.3`, `α_welfare=0.5`, `α_stress=0.2`, CVaR `α=0.95`.

## Components

| Component | Description |
|-----------|-------------|
| **BuildingSimulator** | Synthetic or CityLearn-based building energy profiles with temperature-demand coupling |
| **MarketModel** | TOU baseline + AR(1) noise + regime-switching price spikes |
| **HeterogeneousCustomerModel** | Four consumer types (price-sensitive, eco-conscious, neutral, reluctant) with fatigue |
| **GridStressCalculator** | Normalized demand, price, and thermal stress indicators in [0,1] |
| **OperationalSavingsGenerator** | Daily credit budget with seasonal variation |
| **RewardComputer** | Multi-objective step reward + episode-level CVaR computation |

## Configuration

Key parameters (full list in `configs/default_config.yaml`):

```python
config = {
    'mode': 'hourly',              # 'hourly' or 'daily'
    'num_buildings': 50,           # Number of simulated buildings
    'c_max': 0.10,                 # Max credit ($/kWh)
    'retail_price': 0.15,          # Retail electricity price ($/kWh)
    'daily_budget_mean': 100.0,    # Mean daily credit budget ($)
    'daily_budget_std': 20.0,
    'episode_length_days': 1,      # Multi-day episodes supported
    'spike_model': 'regime_switching',  # or 'bernoulli'
    'cvar_alpha': 0.95,
    'verbose': 0,
    'random_start': False,         # Set False for fast evaluation loops
}
```

## Baseline Policies

Four baseline policies are provided:

| Policy | Description |
|--------|-------------|
| `NoCreditPolicy` | Never issues credits (lower bound on consumer welfare) |
| `UniformCreditPolicy` | Fixed credit amount at every step |
| `RuleBasedPolicy` | Heuristic based on price and stress thresholds |
| `BudgetAwareRulePolicy` | Rule-based with budget-conservation scaling |

```python
from risk_aware_grid.baselines import NoCreditPolicy, UniformCreditPolicy, RuleBasedPolicy
```

## Risk-Aware Algorithms

Two risk-aware RL algorithms are provided (require `stable-baselines3` and `sb3-contrib`):

| Algorithm | Description |
|-----------|-------------|
| `CVaRPPO` | PPO with Lagrangian CVaR constraint via dual variable updates |
| `WCSAC` | Worst-case SAC using TQC quantile dropping for distributional robustness |

```python
from risk_aware_grid.algorithms import CVaRPPO, WCSAC
```

## Reproducing Paper Figures

All figures from the paper can be regenerated with:

```bash
conda run -n dr-gym python scripts/generate_rlc_figures.py
```

Figures are saved to `figures/`. Pre-trained PPO model expected at
`notebooks/models/rlc_ppo_quick.zip` (trained at N=50, 200k steps).

## Running Tests

```bash
pytest                          # All tests
pytest tests/test_env.py -v     # Environment tests
pytest tests/test_components.py -v  # Component tests
pytest --cov=src/risk_aware_grid    # With coverage
```

## License

MIT License. See [LICENSE](LICENSE) for details.
