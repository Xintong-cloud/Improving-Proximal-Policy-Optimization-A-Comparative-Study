import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def run_random_lunarlander(episodes=500, max_timesteps=1000):
    """
    Run random policy on LunarLander-v3
    """
    env = gym.make("LunarLander-v3")

    episode_rewards = []
    avg_rewards = []

    for episode in tqdm(range(episodes), desc="Random LunarLander"):
        state, _ = env.reset()
        episode_reward = 0

        for _ in range(max_timesteps):
            action = env.action_space.sample()  # random action
            state, reward, terminated, truncated, _ = env.step(action)

            episode_reward += reward

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        avg_rewards.append(np.mean(episode_rewards[-100:]))

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_rewards[-1]:.2f}")

    env.close()
    return episode_rewards, avg_rewards


def plot_results(rewards, avg_rewards, save_path="random_lunarlander_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Random Policy on LunarLander-v3")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()


if __name__ == "__main__":
    print("Starting Random Policy on LunarLander-v3...")

    rewards, avg_rewards = run_random_lunarlander(
        episodes=500,
        max_timesteps=1000
    )

    plot_results(rewards, avg_rewards, save_path="random_lunarlander_results.png")

    print("\nExperiment completed!")
    print("- Reward curve saved as 'random_lunarlander_results.png'")
    print(f"- Final Average Reward (last 100): {avg_rewards[-1]:.2f}")
