"""Experiment utilities for DR-Gym evaluation.

Shared functions for environment creation, policy evaluation, statistical
testing, equity metrics, visualization, and model I/O used across all
experiment notebooks.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config, merge_configs

# ---------------------------------------------------------------------------
# Environment creation
# ---------------------------------------------------------------------------


DEFAULT_OVERRIDES: Dict[str, Any] = {"verbose": 0}


def make_env(
    config_overrides: Optional[Dict[str, Any]] = None,
    seed: Optional[int] = None,
) -> DemandResponseEnv:
    """Create a single DemandResponseEnv with optional overrides.

    Args:
        config_overrides: Dictionary of config values to override defaults.
        seed: Random seed for the environment.

    Returns:
        Configured environment instance.
    """
    config = get_default_config()
    config = merge_configs(config, DEFAULT_OVERRIDES)
    if config_overrides:
        config = merge_configs(config, config_overrides)
    if seed is not None:
        config["seed"] = seed
    return DemandResponseEnv(config=config)


def make_vec_env(
    n_envs: int = 4,
    config_overrides: Optional[Dict[str, Any]] = None,
    seed: int = 42,
):
    """Create a vectorized environment using SB3's DummyVecEnv.

    Args:
        n_envs: Number of parallel environments.
        config_overrides: Config overrides applied to all envs.
        seed: Base seed (each env gets seed + i).

    Returns:
        DummyVecEnv with n_envs environments.
    """
    from stable_baselines3.common.vec_env import DummyVecEnv

    def _make(i):
        def _init():
            return make_env(config_overrides, seed=seed + i)
        return _init

    return DummyVecEnv([_make(i) for i in range(n_envs)])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_policy(
    env: DemandResponseEnv,
    policy,
    n_episodes: int = 10,
    seed: int = 0,
) -> Dict[str, Any]:
    """Evaluate a policy for n_episodes and collect metrics.

    Args:
        env: Environment to evaluate in.
        policy: Object with a `predict(obs)` or `act(obs)` method,
                or a callable (obs -> action).
        n_episodes: Number of episodes to evaluate.
        seed: Starting seed for reproducibility.

    Returns:
        Dictionary of aggregated metrics (rewards, CVaR, etc.).
    """
    episode_rewards = []
    episode_cvars = []
    episode_summaries = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        total_reward = 0.0
        done = False

        while not done:
            if hasattr(policy, "predict"):
                action, _ = policy.predict(obs, deterministic=True)
            elif hasattr(policy, "select_action"):
                action = policy.select_action(obs)
            elif callable(policy):
                action = policy(obs)
            else:
                action = policy.act(obs)

            if not isinstance(action, np.ndarray):
                action = np.array([action])

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

        episode_rewards.append(total_reward)
        if "episode_cvar" in info:
            episode_cvars.append(info["episode_cvar"])
        if "episode_summary" in info:
            episode_summaries.append(info["episode_summary"])

    return {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "rewards": episode_rewards,
        "mean_cvar": float(np.mean(episode_cvars)) if episode_cvars else None,
        "std_cvar": float(np.std(episode_cvars)) if episode_cvars else None,
        "cvars": episode_cvars,
        "summaries": episode_summaries,
    }


def collect_trajectories(
    env: DemandResponseEnv,
    policy,
    n_episodes: int = 5,
    seed: int = 0,
) -> List[Dict[str, List]]:
    """Collect full trajectories (obs, action, reward, info per step).

    Args:
        env: Environment.
        policy: Policy with predict/act/callable interface.
        n_episodes: Number of episodes.
        seed: Starting seed.

    Returns:
        List of trajectory dicts, each with keys: obs, actions, rewards, infos.
    """
    trajectories = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        traj: Dict[str, List] = {"obs": [obs.copy()], "actions": [], "rewards": [], "infos": []}
        done = False

        while not done:
            if hasattr(policy, "predict"):
                action, _ = policy.predict(obs, deterministic=True)
            elif hasattr(policy, "select_action"):
                action = policy.select_action(obs)
            elif callable(policy):
                action = policy(obs)
            else:
                action = policy.act(obs)

            if not isinstance(action, np.ndarray):
                action = np.array([action])

            obs, reward, terminated, truncated, info = env.step(action)
            traj["obs"].append(obs.copy())
            traj["actions"].append(action.copy())
            traj["rewards"].append(reward)
            traj["infos"].append(info)
            done = terminated or truncated

        trajectories.append(traj)
    return trajectories


# ---------------------------------------------------------------------------
# Cross-scenario CVaR evaluation
# ---------------------------------------------------------------------------


def compute_cross_scenario_cvar(
    env: DemandResponseEnv,
    policy,
    n_episodes: int = 100,
    alpha: float = 0.95,
    seed: int = 0,
) -> float:
    """Compute CVaR over pooled per-customer bills across multiple episodes.

    Runs n_episodes, collects per-customer total bills for each, pools all
    bills across episodes, and computes CVaR at the given alpha level.

    Args:
        env: Environment to evaluate in.
        policy: Policy with predict/select_action/callable interface.
        n_episodes: Number of episodes to run.
        alpha: CVaR confidence level (e.g., 0.95 = worst 5%).
        seed: Starting seed for reproducibility.

    Returns:
        CVaR value computed on pooled bill distribution.
    """
    pooled_bills = compute_cross_scenario_bill_distribution(
        env, policy, n_episodes=n_episodes, seed=seed
    )
    if len(pooled_bills) == 0:
        return 0.0

    var_threshold = np.quantile(pooled_bills, alpha)
    worst_bills = pooled_bills[pooled_bills >= var_threshold]
    return float(worst_bills.mean()) if len(worst_bills) > 0 else float(var_threshold)


def compute_cross_scenario_bill_distribution(
    env: DemandResponseEnv,
    policy,
    n_episodes: int = 100,
    seed: int = 0,
) -> np.ndarray:
    """Collect pooled per-customer total bills across multiple episodes.

    Args:
        env: Environment to evaluate in.
        policy: Policy with predict/select_action/callable interface.
        n_episodes: Number of episodes to run.
        seed: Starting seed for reproducibility.

    Returns:
        1-D array of total bills, shape (n_episodes * num_buildings,).
    """
    all_bills = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False

        while not done:
            if hasattr(policy, "predict"):
                action, _ = policy.predict(obs, deterministic=True)
            elif hasattr(policy, "select_action"):
                action = policy.select_action(obs)
            elif callable(policy):
                action = policy(obs)
            else:
                action = policy.act(obs)

            if not isinstance(action, np.ndarray):
                action = np.array([action])

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Collect per-customer total bills from this episode
        bill_dist = env.reward_computer.get_bill_distribution()
        if len(bill_dist) > 0:
            all_bills.append(bill_dist)

    if not all_bills:
        return np.array([])

    return np.concatenate(all_bills)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------


def welch_t_test(
    a: np.ndarray, b: np.ndarray
) -> Dict[str, float]:
    """Welch's t-test for unequal variances.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Dict with t_statistic, p_value, cohens_d, and effect interpretation.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n_a, n_b = len(a), len(b)
    mean_a, mean_b = a.mean(), b.mean()
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)

    se = np.sqrt(var_a / n_a + var_b / n_b)
    t_stat = (mean_a - mean_b) / se if se > 0 else 0.0

    # Welch-Satterthwaite degrees of freedom
    num = (var_a / n_a + var_b / n_b) ** 2
    denom = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    df = num / denom if denom > 0 else 1.0

    # Two-sided p-value using scipy if available, else approximate
    try:
        from scipy import stats as sp_stats
        p_val = float(2 * sp_stats.t.sf(abs(t_stat), df))
    except ImportError:
        # Rough approximation for large df
        p_val = float(2 * np.exp(-0.5 * t_stat ** 2))

    d = cohens_d(a, b)
    return {"t_statistic": float(t_stat), "p_value": p_val, "cohens_d": d, "df": float(df)}


def bootstrap_ci(
    data: np.ndarray,
    stat_fn=np.mean,
    n_bootstrap: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap confidence interval.

    Args:
        data: 1-D array of observations.
        stat_fn: Statistic function to apply.
        n_bootstrap: Number of bootstrap resamples.
        alpha: Significance level (0.05 for 95% CI).
        seed: Random seed.

    Returns:
        Tuple of (point_estimate, lower_bound, upper_bound).
    """
    data = np.asarray(data)
    rng = np.random.default_rng(seed)
    point = float(stat_fn(data))
    boot_stats = []
    for _ in range(n_bootstrap):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_stats.append(float(stat_fn(sample)))
    boot_stats = np.array(boot_stats)
    lower = float(np.percentile(boot_stats, 100 * alpha / 2))
    upper = float(np.percentile(boot_stats, 100 * (1 - alpha / 2)))
    return point, lower, upper


def ks_test_with_report(
    a: np.ndarray, b: np.ndarray
) -> Dict[str, float]:
    """Two-sample Kolmogorov-Smirnov test.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Dict with ks_statistic, p_value.
    """
    try:
        from scipy import stats as sp_stats
        result = sp_stats.ks_2samp(a, b)
        return {"ks_statistic": float(result.statistic), "p_value": float(result.pvalue)}
    except ImportError:
        return {"ks_statistic": float("nan"), "p_value": float("nan")}


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size.

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        Cohen's d value.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    pooled_std = np.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
        / (len(a) + len(b) - 2)
    )
    if pooled_std == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled_std)


# ---------------------------------------------------------------------------
# Equity metrics
# ---------------------------------------------------------------------------


def gini_coefficient(values: np.ndarray) -> float:
    """Compute Gini coefficient of a distribution.

    Args:
        values: 1-D array of non-negative values.

    Returns:
        Gini coefficient in [0, 1]. 0 = perfect equality.
    """
    values = np.sort(np.asarray(values, dtype=float))
    n = len(values)
    if n == 0 or values.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return float((2 * np.sum(index * values) - (n + 1) * np.sum(values)) / (n * np.sum(values)))


def lorenz_curve(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Lorenz curve coordinates.

    Args:
        values: 1-D array of non-negative values.

    Returns:
        Tuple of (cumulative_population_fraction, cumulative_value_fraction).
    """
    values = np.sort(np.asarray(values, dtype=float))
    cum_values = np.cumsum(values)
    total = cum_values[-1] if len(cum_values) > 0 else 1.0
    cum_pop = np.arange(1, len(values) + 1) / len(values)
    cum_val = cum_values / total
    # Prepend (0, 0)
    return np.concatenate([[0], cum_pop]), np.concatenate([[0], cum_val])


def percentile_ratio(values: np.ndarray, high: float = 90, low: float = 10) -> float:
    """Compute ratio of high-to-low percentile values.

    Args:
        values: 1-D array of values.
        high: Upper percentile (default 90).
        low: Lower percentile (default 10).

    Returns:
        Ratio of high percentile to low percentile.
    """
    values = np.asarray(values, dtype=float)
    p_high = np.percentile(values, high)
    p_low = np.percentile(values, low)
    if p_low == 0:
        return float("inf") if p_high > 0 else 1.0
    return float(p_high / p_low)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_training_curves(
    log_data: Dict[str, list],
    title: str = "Training Curves",
    save_path: Optional[str] = None,
):
    """Plot training reward/CVaR curves.

    Args:
        log_data: Dict with keys like 'rewards', 'cvars', 'timesteps'.
        title: Plot title.
        save_path: Optional path to save figure.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    if "rewards" in log_data:
        axes[0].plot(log_data.get("timesteps", range(len(log_data["rewards"]))),
                     log_data["rewards"])
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Episode Reward")
        axes[0].set_title("Reward")

    if "cvars" in log_data:
        axes[1].plot(log_data.get("timesteps", range(len(log_data["cvars"]))),
                     log_data["cvars"])
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("CVaR")
        axes[1].set_title("CVaR")

    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def plot_pareto_frontier(
    results: List[Dict[str, float]],
    x_key: str = "mean_reward",
    y_key: str = "mean_cvar",
    labels: Optional[List[str]] = None,
    title: str = "Pareto Frontier",
    save_path: Optional[str] = None,
):
    """Plot Pareto frontier of reward vs risk.

    Args:
        results: List of result dicts with x_key and y_key.
        x_key: Key for x-axis metric.
        y_key: Key for y-axis metric.
        labels: Optional labels for each point.
        title: Plot title.
        save_path: Optional path to save figure.
    """
    import matplotlib.pyplot as plt

    x = [r[x_key] for r in results]
    y = [r[y_key] for r in results]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, s=100, zorder=5)

    if labels:
        for i, label in enumerate(labels):
            ax.annotate(label, (x[i], y[i]), textcoords="offset points",
                       xytext=(5, 5), fontsize=9)

    ax.set_xlabel(x_key.replace("_", " ").title())
    ax.set_ylabel(y_key.replace("_", " ").title())
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def save_figure(
    fig,
    path: Optional[str] = None,
    dpi: int = 300,
    formats: Optional[tuple] = None,
) -> None:
    """Save a matplotlib figure if path is provided.

    Args:
        fig: Matplotlib figure.
        path: Output file path (e.g., 'figures/plot.png').
        dpi: Resolution (default 300 for publication quality).
        formats: Optional tuple of extra formats (e.g., ('pdf',)).
                 If provided, also saves in those formats alongside the
                 primary path.
    """
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        # Save additional formats
        if formats:
            for fmt in formats:
                extra_path = p.with_suffix(f".{fmt}")
                fig.savefig(extra_path, dpi=dpi, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------


def save_model(model, path: str) -> None:
    """Save an RL model (SB3 or custom wrapper).

    Args:
        model: Model with a .save() method, or a CVaRPPO/WCSAC wrapper.
        path: File path (without extension).
    """
    if hasattr(model, "model"):
        # Custom wrapper (CVaRPPO, WCSAC)
        model.save(path)
    else:
        model.save(path)


def load_models(
    paths: Dict[str, str],
    env=None,
) -> Dict[str, Any]:
    """Load multiple models from disk.

    Args:
        paths: Dict mapping model names to file paths.
        env: Optional environment for model loading.

    Returns:
        Dict mapping model names to loaded model objects.
    """
    from stable_baselines3 import PPO
    models = {}
    for name, path in paths.items():
        p = Path(path)
        if not p.exists() and not p.with_suffix(".zip").exists():
            print(f"Warning: model file not found: {path}")
            continue
        models[name] = PPO.load(path, env=env)
    return models
