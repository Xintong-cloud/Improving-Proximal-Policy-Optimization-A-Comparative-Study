import sys
import os
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ppo', 'original'))

import gymnasium as gym
import torch
import matplotlib.pyplot as plt
from ppo_for_descrete import PPO
import numpy as np
from tqdm import tqdm


def train_lunar_lander(episodes=1000, max_timesteps=1000, model_path="lunar_lander_best.pt"):
    """
    Train PPO on LunarLander-v3 environment
    """
    env = gym.make("LunarLander-v3")
    state_dim = env.observation_space.shape[0]   # 8
    action_dim = env.action_space.n              # 4

    ppo = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        lr=3e-4,
        gamma=0.99,
        epsilon=0.2,
        c1=0.5,
        c2=0.01,
        n_epochs=10,
        batch_size=64
    )

    episode_rewards = []
    avg_rewards = []
    best_avg_reward = -float("inf")

    for episode in tqdm(range(episodes), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0

        states, actions, log_probs, rewards, dones = [], [], [], [], []

        for _ in range(max_timesteps):
            state_tensor = torch.tensor(state, dtype=torch.float32, device=ppo.device)
            action, log_prob, _ = ppo.actor_critic.get_action(state_tensor)

            discrete_action = action.item()

            next_state, reward, terminated, truncated, _ = env.step(discrete_action)
            done = terminated or truncated

            states.append(state)
            actions.append(discrete_action)
            log_probs.append(log_prob.item())
            rewards.append(reward)
            dones.append(done)

            state = next_state
            episode_reward += reward

            if done:
                break

        ppo.update(states, actions, log_probs, rewards, dones, next_state)

        episode_rewards.append(episode_reward)
        avg_reward = np.mean(episode_rewards[-100:])
        avg_rewards.append(avg_reward)

        if episode >= 100 and avg_reward > best_avg_reward:
            best_avg_reward = avg_reward
            ppo.save(model_path)

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_reward:.2f}")

    env.close()
    return ppo, episode_rewards, avg_rewards


def plot_results(rewards, avg_rewards, save_path="lunar_lander_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("LunarLander-v3 Training Progress")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def record_demo(ppo_agent, episodes=3):
    """
    Run demo with trained agent
    """
    env = gym.make("LunarLander-v3", render_mode="human")

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        total_reward = 0

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32, device=ppo_agent.device)

            with torch.no_grad():
                logits, _ = ppo_agent.actor_critic(state_tensor.unsqueeze(0))
                action = torch.argmax(logits, dim=-1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        print(f"Demo episode {ep + 1}: total reward = {total_reward}")

    env.close()


if __name__ == "__main__":
    print("Starting LunarLander-v3 demonstration...")

    ppo, rewards, avg_rewards = train_lunar_lander(
        episodes=1000,
        max_timesteps=1000,
        model_path="lunar_lander_best.pt"
    )

    plot_results(rewards, avg_rewards)

    print("\nTraining completed!")
    print("- Training plot saved as 'lunar_lander_results.png'")
    print("- Best model saved as 'lunar_lander_best.pt'")

    best_ppo = PPO(8, 4)
    best_ppo.load("lunar_lander_best.pt")

    print("\nRunning demo with best model...")
    record_demo(best_ppo, episodes=3)
