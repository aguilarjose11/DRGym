"""Example: Random agent running in the Risk-Aware Grid Environment.

This script demonstrates basic environment usage with a random agent.
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config


def run_random_agent(num_episodes: int = 5, seed: int = 42):
    """Run random agent for specified number of episodes.

    Args:
        num_episodes: Number of episodes to run.
        seed: Random seed for reproducibility.
    """
    # Create environment
    config = get_default_config()
    config["num_buildings"] = 5
    config["seed"] = seed
    env = DemandResponseEnv(config=config)

    print("=" * 60)
    print("Risk-Aware Grid Environment - Random Agent Demo")
    print("=" * 60)
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space}")
    print(f"Mode: {config['mode']}")
    print(f"Number of buildings: {config['num_buildings']}")
    print("=" * 60)

    episode_rewards = []
    episode_cvars = []

    for episode in range(num_episodes):
        obs, info = env.reset(seed=seed + episode)
        episode_reward = 0.0
        step_count = 0

        print(f"\nEpisode {episode + 1}/{num_episodes}")
        print("-" * 40)

        done = False
        while not done:
            # Random action
            action = env.action_space.sample()

            # Take step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            step_count += 1

            # Print progress every few steps
            if step_count % 6 == 0 or done:
                print(
                    f"  Step {step_count:2d}: "
                    f"Credit=${action[0]:.3f}/kWh, "
                    f"Reward={reward:.4f}, "
                    f"Budget=${info['budget_remaining']:.2f}"
                )

        # Episode complete
        episode_rewards.append(episode_reward)
        if "episode_cvar" in info:
            episode_cvars.append(info["episode_cvar"])

        print(f"\nEpisode {episode + 1} Summary:")
        print(f"  Total Reward: {episode_reward:.4f}")
        print(f"  Total Steps: {step_count}")
        print(f"  CVaR: {info.get('episode_cvar', 'N/A'):.4f}")
        print(f"  Budget Remaining: ${info['budget_remaining']:.2f}")

    # Overall summary
    print("\n" + "=" * 60)
    print("Overall Summary")
    print("=" * 60)
    print(f"Mean Episode Reward: {np.mean(episode_rewards):.4f}")
    print(f"Std Episode Reward: {np.std(episode_rewards):.4f}")
    if episode_cvars:
        print(f"Mean CVaR: {np.mean(episode_cvars):.4f}")

    env.close()
    return episode_rewards, episode_cvars


if __name__ == "__main__":
    run_random_agent(num_episodes=3)
