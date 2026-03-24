import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.distributions import Categorical
from tqdm import tqdm


class PolicyNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, state):
        logits = self.net(state)
        return torch.softmax(logits, dim=-1)


def compute_returns(rewards, gamma=0.99):
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    returns = torch.tensor(returns, dtype=torch.float32)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    return returns


def train_reinforce_lunarlander(episodes=1000, max_timesteps=1000, gamma=0.99, lr=5e-4):
    env = gym.make("LunarLander-v3")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    policy = PolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    episode_rewards = []
    avg_rewards = []
    best_avg_reward = -float("inf")

    for episode in tqdm(range(episodes), desc="Training REINFORCE LunarLander"):
        state, _ = env.reset()

        log_probs = []
        rewards = []
        episode_reward = 0

        for _ in range(max_timesteps):
            state_tensor = torch.tensor(state, dtype=torch.float32)
            probs = policy(state_tensor)
            dist = Categorical(probs)
            action = dist.sample()

            next_state, reward, terminated, truncated, _ = env.step(action.item())

            log_probs.append(dist.log_prob(action))
            rewards.append(reward)
            episode_reward += reward

            state = next_state

            if terminated or truncated:
                break

        returns = compute_returns(rewards, gamma)

        loss = []
        for log_prob, G in zip(log_probs, returns):
            loss.append(-log_prob * G)
        loss = torch.stack(loss).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_rewards.append(episode_reward)
        avg_rewards.append(np.mean(episode_rewards[-100:]))

        if episode >= 100 and avg_rewards[-1] > best_avg_reward:
            best_avg_reward = avg_rewards[-1]
            torch.save(policy.state_dict(), "reinforce_lunarlander_best.pth")

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_rewards[-1]:.2f}")

    env.close()
    return policy, episode_rewards, avg_rewards


def plot_results(rewards, avg_rewards, save_path="reinforce_lunarlander_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("REINFORCE on LunarLander-v3")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()


def demo(policy, episodes=3):
    env = gym.make("LunarLander-v3", render_mode="human")

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            state_tensor = torch.tensor(state, dtype=torch.float32)
            with torch.no_grad():
                probs = policy(state_tensor)
                action = torch.argmax(probs).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        print(f"Demo episode {ep + 1}: total reward = {total_reward}")

    env.close()


if __name__ == "__main__":
    print("Starting REINFORCE on LunarLander-v3...")

    policy, rewards, avg_rewards = train_reinforce_lunarlander(
        episodes=1000,
        max_timesteps=1000,
        gamma=0.99,
        lr=5e-4
    )

    torch.save(policy.state_dict(), "reinforce_lunarlander_final.pth")
    plot_results(rewards, avg_rewards, save_path="reinforce_lunarlander_results.png")

    print("\nTraining completed!")
    print("- Final model saved as 'reinforce_lunarlander_final.pth'")
    print("- Best model saved as 'reinforce_lunarlander_best.pth'")
    print("- Reward curve saved as 'reinforce_lunarlander_results.png'")

    print("\nRunning demo...")
    best_policy = PolicyNetwork(8, 4)
    best_policy.load_state_dict(torch.load("reinforce_lunarlander_best.pth"))
    demo(best_policy, episodes=3)
