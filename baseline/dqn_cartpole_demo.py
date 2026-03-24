import random
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )

    def __len__(self):
        return len(self.buffer)


def train_dqn_cartpole(
    episodes=500,
    max_timesteps=500,
    gamma=0.99,
    lr=1e-3,
    batch_size=64,
    buffer_capacity=50000,
    min_buffer_size=1000,
    target_update_freq=20,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.995
):
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = "cuda" if torch.cuda.is_available() else "cpu"

    q_net = QNetwork(state_dim, action_dim).to(device)
    target_net = QNetwork(state_dim, action_dim).to(device)
    target_net.load_state_dict(q_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    epsilon = epsilon_start
    episode_rewards = []
    avg_rewards = []

    for episode in tqdm(range(episodes), desc="Training DQN CartPole"):
        state, _ = env.reset()
        episode_reward = 0

        for _ in range(max_timesteps):
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                    action = q_net(state_tensor).argmax(dim=1).item()

            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if len(replay_buffer) >= min_buffer_size:
                states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

                states = torch.tensor(states, dtype=torch.float32, device=device)
                actions = torch.tensor(actions, dtype=torch.long, device=device).unsqueeze(1)
                rewards = torch.tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
                next_states = torch.tensor(next_states, dtype=torch.float32, device=device)
                dones = torch.tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

                q_values = q_net(states).gather(1, actions)

                with torch.no_grad():
                    next_q_values = target_net(next_states).max(dim=1, keepdim=True)[0]
                    target_q = rewards + gamma * next_q_values * (1 - dones)

                loss = nn.MSELoss()(q_values, target_q)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            if done:
                break

        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        if (episode + 1) % target_update_freq == 0:
            target_net.load_state_dict(q_net.state_dict())

        episode_rewards.append(episode_reward)
        avg_rewards.append(np.mean(episode_rewards[-100:]))

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_rewards[-1]:.2f}, Epsilon: {epsilon:.3f}")

    env.close()
    return q_net, episode_rewards, avg_rewards, device


def plot_results(rewards, avg_rewards, save_path="dqn_cartpole_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("DQN on CartPole-v1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()


def demo(q_net, device, episodes=3):
    env = gym.make("CartPole-v1", render_mode="human")

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                action = q_net(state_tensor).argmax(dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        print(f"Demo episode {ep + 1}: total reward = {total_reward}")

    env.close()


if __name__ == "__main__":
    print("Starting DQN on CartPole-v1...")

    q_net, rewards, avg_rewards, device = train_dqn_cartpole(
        episodes=500,
        max_timesteps=500
    )

    torch.save(q_net.state_dict(), "dqn_cartpole.pth")
    plot_results(rewards, avg_rewards, save_path="dqn_cartpole_results.png")

    print("\nTraining completed!")
    print("- Model saved as 'dqn_cartpole.pth'")
    print("- Reward curve saved as 'dqn_cartpole_results.png'")

    print("\nRunning demo...")
    demo(q_net, device, episodes=3)
