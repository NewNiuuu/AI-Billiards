"""
main.py: MVP Validation Loop for AI-Billiards.

A simple Random Agent baseline that demonstrates the RL training loop:
Episode -> Steps -> Action -> Reward -> Repeat
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from src.envs.billiards_env import BilliardsEnv


def main():
    """Run the random agent validation loop."""
    num_episodes = 3
    max_steps = 5

    print("=" * 60)
    print("AI-Billiards - Random Agent Validation Loop")
    print("=" * 60)
    print(f"Configuration: {num_episodes} episodes, {max_steps} max steps each")
    print("=" * 60)

    # Initialize environment with GUI
    env = BilliardsEnv(render_mode="human")

    total_rewards = []

    for episode in range(1, num_episodes + 1):
        print(f"\n{'─' * 60}")
        print(f"Episode {episode}/{num_episodes}")
        print(f"{'─' * 60}")

        # Reset environment
        obs, info = env.reset()
        episode_reward = 0.0

        for step in range(1, max_steps + 1):
            # Sample random action
            action = env.action_space.sample()

            # Execute step
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

            # Log step result
            print(
                f"  Episode {episode:2d} | "
                f"Step {step}/{max_steps} | "
                f"Action: [{action[0]:7.4f}, {action[1]:7.4f}] | "
                f"Reward: {reward:8.4f} | "
                f"Distance: {info['distance_between_balls']:.4f}"
            )

            # Check for early termination
            if terminated or truncated:
                print(f"  [Episode ended early: terminated={terminated}, truncated={truncated}]")
                break

        total_rewards.append(episode_reward)
        print(f"  Episode {episode} Total Reward: {episode_reward:.4f}")

    print(f"\n{'=' * 60}")
    print("Training Loop Complete")
    print(f"{'=' * 60}")
    print(f"Episode Rewards: {[f'{r:.4f}' for r in total_rewards]}")
    print(f"Average Reward:   {sum(total_rewards) / len(total_rewards):.4f}")
    print(f"{'=' * 60}")

    # Clean up
    env.close()
    print("\nEnvironment closed. Goodbye!")


if __name__ == "__main__":
    main()
