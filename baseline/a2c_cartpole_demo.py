import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.distributions import Categorical
from tqdm import tqdm


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = self.shared(state)
        logits = self.actor(x)
        value = self.critic(x)
        return logits, value


def train_a2c_cartpole(episodes=500, max_timesteps=500, gamma=0.99, lr=1e-3):
    env = gym.make("CartPole-v1")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ActorCritic(state_dim, action_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    episode_rewards = []
    avg_rewards = []

    for episode in tqdm(range(episodes), desc="Training A2C CartPole"):
        state, _ = env.reset()
        episode_reward = 0

        log_probs = []
        values = []
        rewards = []

        for _ in range(max_timesteps):
            state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            logits, value = model(state_tensor)
            dist = Categorical(logits=logits)
            action = dist.sample()

            next_state, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated

            log_probs.append(dist.log_prob(action))
            values.append(value.squeeze())
            rewards.append(reward)

            state = next_state
            episode_reward += reward

            if done:
                break

        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        values = torch.stack(values)
        log_probs = torch.stack(log_probs)

        advantages = returns - values.detach()

        actor_loss = -(log_probs * advantages).mean()
        critic_loss = ((returns - values) ** 2).mean()
        loss = actor_loss + 0.5 * critic_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        episode_rewards.append(episode_reward)
        avg_rewards.append(np.mean(episode_rewards[-100:]))

        if (episode + 1) % 50 == 0:
            print(f"Episode {episode + 1}, Average Reward (last 100): {avg_rewards[-1]:.2f}")

    env.close()
    return model, episode_rewards, avg_rewards, device


def plot_results(rewards, avg_rewards, save_path="a2c_cartpole_results.png"):
    plt.figure(figsize=(12, 6))
    plt.plot(rewards, alpha=0.3, label="Episode Reward")
    plt.plot(avg_rewards, label="Average Reward (100 episodes)")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("A2C on CartPole-v1")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()
    plt.close()


def demo(model, device, episodes=3):
    env = gym.make("CartPole-v1", render_mode="human")

    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
                logits, _ = model(state_tensor)
                action = torch.argmax(logits, dim=1).item()

            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

        print(f"Demo episode {ep + 1}: total reward = {total_reward}")

    env.close()


if __name__ == "__main__":
    print("Starting A2C on CartPole-v1...")

    model, rewards, avg_rewards, device = train_a2c_cartpole(
        episodes=500,
        max_timesteps=500,
        gamma=0.99,
        lr=1e-3
    )

    torch.save(model.state_dict(), "a2c_cartpole.pth")
    plot_results(rewards, avg_rewards, save_path="a2c_cartpole_results.png")

    print("\nTraining completed!")
    print("- Model saved as 'a2c_cartpole.pth'")
    print("- Reward curve saved as 'a2c_cartpole_results.png'")

    print("\nRunning demo...")
    demo(model, device, episodes=3)
