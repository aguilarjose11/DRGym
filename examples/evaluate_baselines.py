"""Example: Evaluate and compare baseline policies.

This script runs all baseline policies and compares their performance.
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
from typing import Dict, List, Any

# Simulator imports
from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config

# Baseline imports
from risk_aware_grid.baselines import (
    NoCreditPolicy,
    UniformCreditPolicy,
    RuleBasedPolicy,
    BudgetAwareRulePolicy,
    ForecastAwareBudgetPolicy,
)


def evaluate_policy(
    policy,
    env: DemandResponseEnv,
    num_episodes: int = 100,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate a policy over multiple episodes.

    Args:
        policy: Policy to evaluate (must have select_action method).
        env: Environment instance.
        num_episodes: Number of evaluation episodes.
        seed: Base random seed.

    Returns:
        Dictionary with evaluation metrics.
    """
    returns = []
    cvars = []
    consumer_costs = []
    credits_issued = []
    stress_levels = []

    for episode in range(num_episodes):
        obs, info = env.reset(seed=seed + episode)
        policy.reset() if hasattr(policy, 'reset') else None

        episode_return = 0.0
        episode_stress = []

        done = False
        while not done:
            action = policy.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_return += reward
            episode_stress.append(info.get("grid_stress", 0))

        returns.append(episode_return)
        if "episode_cvar" in info:
            cvars.append(info["episode_cvar"])
        if "episode_summary" in info:
            summary = info["episode_summary"]
            consumer_costs.append(summary.get("total_consumer_cost", 0))
        credits_issued.append(info.get("cumulative_credits", 0))
        stress_levels.append(np.mean(episode_stress))

    return {
        "mean_return": np.mean(returns),
        "std_return": np.std(returns),
        "mean_cvar": np.mean(cvars) if cvars else 0,
        "std_cvar": np.std(cvars) if cvars else 0,
        "mean_consumer_cost": np.mean(consumer_costs) if consumer_costs else 0,
        "mean_credits_issued": np.mean(credits_issued),
        "mean_stress": np.mean(stress_levels),
    }


def main(num_episodes: int = 50):
    """Run baseline comparison.

    Args:
        num_episodes: Number of episodes per policy.
    """
    # Create environment
    config = get_default_config()
    config["num_buildings"] = 5
    env = DemandResponseEnv(config=config)

    # Define policies to evaluate
    policies = {
        "No Credit": NoCreditPolicy(),
        "Uniform (2c)": UniformCreditPolicy(credit_amount=0.02),
        "Uniform (5c)": UniformCreditPolicy(credit_amount=0.05),
        "Uniform (8c)": UniformCreditPolicy(credit_amount=0.08),
        "Rule-Based": RuleBasedPolicy(),
        "Budget-Aware": BudgetAwareRulePolicy(),
        "Forecast-Aware": ForecastAwareBudgetPolicy(),
    }

    print("=" * 70)
    print("Baseline Policy Comparison")
    print("=" * 70)
    print(f"Environment: {config['mode']} mode, {config['num_buildings']} buildings")
    print(f"Episodes per policy: {num_episodes}")
    print("=" * 70)

    results = {}
    for name, policy in policies.items():
        print(f"\nEvaluating: {name}...", end=" ", flush=True)
        results[name] = evaluate_policy(policy, env, num_episodes)
        print("Done")

    # Print results table
    print("\n" + "=" * 70)
    print("Results Summary")
    print("=" * 70)
    print(
        f"{'Policy':<15} {'Return':>10} {'CVaR':>10} "
        f"{'Credits':>10} {'Stress':>10}"
    )
    print("-" * 70)

    for name, metrics in results.items():
        print(
            f"{name:<15} "
            f"{metrics['mean_return']:>10.4f} "
            f"{metrics['mean_cvar']:>10.4f} "
            f"{metrics['mean_credits_issued']:>10.4f} "
            f"{metrics['mean_stress']:>10.4f}"
        )

    # Analysis
    print("\n" + "=" * 70)
    print("Analysis")
    print("=" * 70)

    # Find best policy by CVaR (lowest is best for consumer protection)
    if all("mean_cvar" in r for r in results.values()):
        best_cvar_policy = min(results.items(), key=lambda x: x[1]["mean_cvar"])
        print(f"Best CVaR (lowest): {best_cvar_policy[0]} ({best_cvar_policy[1]['mean_cvar']:.4f})")

    # Find best policy by return (highest is best)
    best_return_policy = max(results.items(), key=lambda x: x[1]["mean_return"])
    print(f"Best Return: {best_return_policy[0]} ({best_return_policy[1]['mean_return']:.4f})")

    # Compare no credit vs uniform credit
    no_credit_cvar = results["No Credit"]["mean_cvar"]
    uniform_5c_cvar = results["Uniform (5c)"]["mean_cvar"]
    improvement = (no_credit_cvar - uniform_5c_cvar) / no_credit_cvar * 100 if no_credit_cvar > 0 else 0
    print(f"CVaR improvement (Uniform 5c vs No Credit): {improvement:.1f}%")

    env.close()
    return results


if __name__ == "__main__":
    main(num_episodes=30)
