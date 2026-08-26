"""Example: Train a PPO agent on the Risk-Aware Grid Environment.

This script demonstrates how to train an RL agent using Stable-Baselines3.
Requires: pip install stable-baselines3
"""

import sys
sys.path.insert(0, 'src')

import numpy as np

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.callbacks import EvalCallback
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    print("stable-baselines3 not installed. Install with: pip install stable-baselines3")

from risk_aware_grid.env import DemandResponseEnv
from risk_aware_grid.utils.config import get_default_config
from risk_aware_grid.baselines import UniformCreditPolicy


def create_env():
    """Factory function to create environment."""
    config = get_default_config()
    config["num_buildings"] = 5
    return DemandResponseEnv(config=config)


def train_ppo(
    total_timesteps: int = 50000,
    eval_freq: int = 5000,
    n_eval_episodes: int = 10,
    seed: int = 42,
):
    """Train PPO agent.

    Args:
        total_timesteps: Total training timesteps.
        eval_freq: Evaluation frequency.
        n_eval_episodes: Number of evaluation episodes.
        seed: Random seed.

    Returns:
        Trained model.
    """
    if not SB3_AVAILABLE:
        print("Cannot train: stable-baselines3 not available")
        return None

    print("=" * 60)
    print("Training PPO Agent")
    print("=" * 60)

    # Create vectorized environment for training
    env = make_vec_env(create_env, n_envs=4, seed=seed)

    # Create evaluation environment
    eval_env = create_env()

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=1.0,  # No discounting for episodic tasks
        gae_lambda=0.95,
        clip_range=0.2,
        verbose=1,
        seed=seed,
        device="cpu"
    )

    # Create evaluation callback
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./models/",
        log_path="./logs/",
        eval_freq=eval_freq,
        n_eval_episodes=n_eval_episodes,
        deterministic=True,
    )

    # Train
    print(f"\nTraining for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    print("\nTraining complete!")
    return model


def evaluate_trained_model(model, num_episodes: int = 20):
    """Evaluate trained model and compare to baseline.

    Args:
        model: Trained SB3 model.
        num_episodes: Number of evaluation episodes.
    """
    env = create_env()
    baseline = UniformCreditPolicy(credit_amount=0.05)

    # Evaluate PPO
    ppo_returns = []
    ppo_cvars = []

    for episode in range(num_episodes):
        obs, _ = env.reset(seed=1000 + episode)
        done = False
        episode_return = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_return += reward

        ppo_returns.append(episode_return)
        if "episode_cvar" in info:
            ppo_cvars.append(info["episode_cvar"])

    # Evaluate baseline
    baseline_returns = []
    baseline_cvars = []

    for episode in range(num_episodes):
        obs, _ = env.reset(seed=1000 + episode)
        done = False
        episode_return = 0.0

        while not done:
            action = baseline.select_action(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_return += reward

        baseline_returns.append(episode_return)
        if "episode_cvar" in info:
            baseline_cvars.append(info["episode_cvar"])

    # Print comparison
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"{'Metric':<20} {'PPO':>15} {'Baseline':>15}")
    print("-" * 60)
    print(f"{'Mean Return':<20} {np.mean(ppo_returns):>15.4f} {np.mean(baseline_returns):>15.4f}")
    print(f"{'Std Return':<20} {np.std(ppo_returns):>15.4f} {np.std(baseline_returns):>15.4f}")
    print(f"{'Mean CVaR':<20} {np.mean(ppo_cvars):>15.4f} {np.mean(baseline_cvars):>15.4f}")

    env.close()


def main():
    """Main function."""
    if not SB3_AVAILABLE:
        print("\nTo use this script, install stable-baselines3:")
        print("  pip install stable-baselines3")
        return

    # Train
    model = train_ppo(total_timesteps=50000)

    if model is not None:
        # Evaluate
        evaluate_trained_model(model, num_episodes=20)

        # Save final model
        model.save("models/ppo_risk_aware_grid")
        print("\nModel saved to models/ppo_risk_aware_grid")


if __name__ == "__main__":
    main()
