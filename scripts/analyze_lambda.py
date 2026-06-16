"""Analyze the effect of the price-elasticity coefficient (lambda) on
environment dynamics and policy outcomes.

Directly addresses Reviewer yY58's concern that lambda=0 makes the model
"effectively open-loop." We show quantitatively how each lambda value creates
a closed-loop price feedback and how that changes reward, CVaR, stress, and
budget outcomes.

Usage:
    python scripts/analyze_lambda.py

Outputs (written to figures/):
    lambda_analysis_raw.csv        — per-episode records
    lambda_analysis_summary.csv    — per-lambda summary statistics
    lambda_metrics.pdf/.png        — 2x2 outcomes grid
    lambda_intraday_prices.pdf/.png — hourly price profiles
    lambda_price_reduction.pdf/.png — price-suppression bar chart
    lambda_table.md                 — Markdown results table
"""

import sys
from pathlib import Path

# Locate repo root robustly (walk up until setup.py is found)
_p = Path(__file__).resolve().parent
while not (_p / "setup.py").exists() and _p != _p.parent:
    _p = _p.parent
REPO_ROOT = _p
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "notebooks"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from risk_aware_grid.baselines.rule_based import BudgetAwareRulePolicy
from experiment_utils import make_env, collect_trajectories
from plot_style import apply_style, save_pub_figure

# ── Experiment configuration ──────────────────────────────────────────────────

LAMBDA_VALUES = [0.0, 0.001, 0.005, 0.01, 0.02]
N_EPISODES = 50
SEED = 42

LAMBDA_LABELS = {
    0.0:   "λ=0.000 (open-loop)",
    0.001: "λ=0.001",
    0.005: "λ=0.005",
    0.01:  "λ=0.010",
    0.02:  "λ=0.020",
}

# Colorblind-friendly sequential palette (light → dark)
LAMBDA_COLORS = ["#999999", "#88CCEE", "#44AA99", "#117733", "#332288"]

FIGURES_DIR = REPO_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)


# ── Data collection ───────────────────────────────────────────────────────────

def collect_lambda_data(
    lambda_values: list,
    n_episodes: int,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Run BudgetAwareRulePolicy for each lambda and return tidy metrics."""
    records = []
    trajs_by_lambda = {}

    for lam in lambda_values:
        print(f"  λ={lam:.3f} ... ", end="", flush=True)
        env = make_env({"price_elasticity_coeff": lam, "verbose": 0})
        policy = BudgetAwareRulePolicy()
        trajs = collect_trajectories(env, policy, n_episodes=n_episodes, seed=seed)
        trajs_by_lambda[lam] = trajs
        env.close()

        for traj in trajs:
            last_info = traj["infos"][-1]
            cum_credits = last_info.get("cumulative_credits", 0.0)
            budget_left = last_info.get("budget_remaining", 0.0)
            initial_budget = cum_credits + budget_left
            budget_util = cum_credits / initial_budget if initial_budget > 0 else 0.0

            step_prices = [info["wholesale_price"] for info in traj["infos"]]
            step_stress  = [info["grid_stress"]     for info in traj["infos"]]
            step_reduct  = [info["total_reduction"]  for info in traj["infos"]]

            records.append({
                "lambda":         lam,
                "episode_reward": float(np.sum(traj["rewards"])),
                "episode_cvar":   last_info.get("episode_cvar", np.nan),
                "mean_price":     float(np.mean(step_prices)),
                "mean_stress":    float(np.mean(step_stress)),
                "mean_reduction": float(np.mean(step_reduct)),
                "budget_util":    float(budget_util),
            })
        print("done")

    return pd.DataFrame(records), trajs_by_lambda


def compute_hourly_prices(trajs_by_lambda: dict) -> dict:
    """Average wholesale price at each of the 24 hours per lambda."""
    hourly = {}
    for lam, trajs in trajs_by_lambda.items():
        price_matrix = np.array([
            [info["wholesale_price"] for info in traj["infos"]]
            for traj in trajs
        ])  # shape: (n_episodes, 24)
        hourly[lam] = price_matrix.mean(axis=0)
    return hourly


# ── Summary statistics ────────────────────────────────────────────────────────

def make_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-lambda statistics from episode-level records."""
    baseline_price = df[df["lambda"] == 0.0]["mean_price"].mean()
    rows = []
    for lam in sorted(df["lambda"].unique()):
        sub = df[df["lambda"] == lam]
        mean_price = sub["mean_price"].mean()
        rows.append({
            "lambda":      lam,
            "mean_price":  mean_price,
            "price_delta": (mean_price - baseline_price) / baseline_price * 100,
            "mean_reward": sub["episode_reward"].mean(),
            "std_reward":  sub["episode_reward"].std(),
            "mean_cvar":   sub["episode_cvar"].mean(),
            "std_cvar":    sub["episode_cvar"].std(),
            "mean_stress": sub["mean_stress"].mean(),
            "budget_util": sub["budget_util"].mean() * 100,
        })
    return pd.DataFrame(rows)


def format_md_table(summary: pd.DataFrame) -> str:
    """Render summary as a GitHub-flavored Markdown table."""
    lines = [
        "## Effect of Price-Elasticity Coefficient (λ) — BudgetAwareRulePolicy, 100 episodes\n",
        "| λ | Mean Price ($/kWh) | Price Δ vs λ=0 (%) | "
        "Mean Reward | Std Reward | CVaR₉₅ | Std CVaR | "
        "Mean Stress | Budget Util. (%) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['lambda']:.3f} "
            f"| {row['mean_price']:.4f} "
            f"| {row['price_delta']:+.2f} "
            f"| {row['mean_reward']:.3f} "
            f"| {row['std_reward']:.3f} "
            f"| {row['mean_cvar']:.4f} "
            f"| {row['std_cvar']:.4f} "
            f"| {row['mean_stress']:.4f} "
            f"| {row['budget_util']:.1f} |"
        )
    return "\n".join(lines)


# ── Figures ───────────────────────────────────────────────────────────────────

def plot_metrics(summary: pd.DataFrame, save: bool = True) -> plt.Figure:
    """2×2 panel: mean price, reward, CVaR, and grid stress vs lambda."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    lams = summary["lambda"].values
    tick_labels = [f"{l:.3f}" for l in lams]

    panels = [
        ("mean_price",  "std_reward",  "Mean Wholesale Price ($/kWh)", "#4477AA"),
        ("mean_reward", "std_reward",  "Mean Episode Reward",           "#228833"),
        ("mean_cvar",   "std_cvar",    "CVaR₉₅ (consumer bills, $)",    "#EE6677"),
        ("mean_stress", None,          "Mean Grid Stress [0–1]",         "#CCBB44"),
    ]

    for ax, (ycol, errcol, ylabel, color) in zip(axes.flat, panels):
        y = summary[ycol].values
        ax.plot(lams, y, "o-", color=color, linewidth=2, markersize=7)
        if errcol and errcol in summary.columns:
            err = summary[errcol].values
            ax.fill_between(lams, y - err, y + err, alpha=0.18, color=color)
        ax.axvline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6,
                   label="Paper default (λ=0)")
        ax.set_xlabel("λ (price_elasticity_coeff)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(lams)
        ax.set_xticklabels(tick_labels, rotation=20, ha="right")

    axes.flat[0].legend(fontsize=9)
    fig.suptitle(
        "Effect of Price-Elasticity Coefficient (λ) — BudgetAwareRulePolicy, 100 episodes",
        fontsize=12, y=1.01,
    )
    fig.tight_layout()
    if save:
        save_pub_figure(fig, "lambda_metrics")
    return fig


def plot_intraday_prices(hourly_prices: dict, save: bool = True) -> plt.Figure:
    """Average intraday price trajectory for each lambda value."""
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hours = np.arange(24)

    for lam, color in zip(sorted(hourly_prices.keys()), LAMBDA_COLORS):
        ax.plot(hours, hourly_prices[lam],
                label=LAMBDA_LABELS[lam], color=color, linewidth=2)

    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean Wholesale Price ($/kWh)")
    ax.set_title(
        "Intraday Price Profile by λ"
        "\n(mean over 100 episodes, BudgetAwareRulePolicy)"
    )
    ax.set_xticks(range(0, 24, 2))
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
    fig.tight_layout()
    if save:
        save_pub_figure(fig, "lambda_intraday_prices")
    return fig


def plot_price_reduction(summary: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Bar chart: mean price reduction (%) relative to lambda=0."""
    apply_style()
    nonzero = summary[summary["lambda"] > 0].copy()
    fig, ax = plt.subplots(figsize=(7, 4))
    xlabels = [f"{l:.3f}" for l in nonzero["lambda"]]
    bars = ax.bar(
        xlabels,
        -nonzero["price_delta"].values,
        color=LAMBDA_COLORS[1:],
        edgecolor="white",
        linewidth=0.8,
        width=0.5,
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=4, fontsize=9)
    ax.set_xlabel("λ (price_elasticity_coeff)")
    ax.set_ylabel("Mean Price Reduction vs λ=0 (%)")
    ax.set_title(
        "Closed-Loop Price Suppression by λ"
        "\n(positive = lower mean price than open-loop baseline)"
    )
    fig.tight_layout()
    if save:
        save_pub_figure(fig, "lambda_price_reduction")
    return fig


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Lambda analysis: λ ∈ {LAMBDA_VALUES}, {N_EPISODES} episodes each, seed={SEED}")

    df, trajs_by_lam = collect_lambda_data(LAMBDA_VALUES, N_EPISODES, SEED)
    summary = make_summary_table(df)
    hourly_prices = compute_hourly_prices(trajs_by_lam)

    md_table = format_md_table(summary)
    print("\n" + md_table + "\n")

    # Save data
    df.to_csv(FIGURES_DIR / "lambda_analysis_raw.csv", index=False)
    summary.to_csv(FIGURES_DIR / "lambda_analysis_summary.csv", index=False)
    (FIGURES_DIR / "lambda_table.md").write_text(md_table)
    print(f"Data saved to {FIGURES_DIR}/")

    # Produce and save figures
    plot_metrics(summary)
    plot_intraday_prices(hourly_prices)
    plot_price_reduction(summary)
    plt.show()
    print("Figures saved to figures/")
