import os
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'ppo', 'original'))

import gymnasium as gym
import torch
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from ppo_for_descrete import PPO


def train_cartpole(episodes=500, max_timesteps=500, model_path="ppo_cartpole.pth"):
    """
    Train PPO on CartPole-v1
    """
    env = gym.make("CartPole-v1")

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    ppo = PPO(state_dim, action_dim)

    episode_rewards = []
    avg_rewards = []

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

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_reward:.2f}")

    env.close()

    ppo.save(model_path)
    print(f"Model saved to: {model_path}")

    return ppo, episode_rewards, avg_rewards


def plot_results(rewards, avg_rewards, save_path="cartpole_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("CartPole-v1 Training Progress")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def record_demo(ppo_agent, episodes=3):
    """
    Run trained agent with rendering
    """
    env = gym.make("CartPole-v1", render_mode="human")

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
    print("Starting CartPole-v1 PPO training...")

    os.makedirs("cartpole_video", exist_ok=True)

    ppo, rewards, avg_rewards = train_cartpole(
        episodes=500,
        max_timesteps=500,
        model_path="ppo_cartpole.pth"
    )

    plot_results(rewards, avg_rewards, save_path="cartpole_results.png")

    print("\nTraining completed!")
    print("- Training plot saved as 'cartpole_results.png'")
    print("- Trained model saved as 'ppo_cartpole.pth'")

    print("\nRunning demo with trained agent...")
    record_demo(ppo, episodes=3)
