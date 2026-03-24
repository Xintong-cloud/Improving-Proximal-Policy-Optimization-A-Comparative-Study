"""
PPO with Reward Normalization and Running Statistics
Improvement: Normalizes rewards using running mean and std for more stable learning,
especially important for environments with varying reward scales like LunarLander.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        logits = self.actor(state)
        value = self.critic(state)
        return logits, value

    def get_action(self, state):
        if state.dim() == 1:
            state = state.unsqueeze(0)

        logits, value = self.forward(state)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)

    def evaluate_actions(self, states, actions):
        logits, values = self.forward(states)
        dist = Categorical(logits=logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()

        return log_probs, entropy, values.squeeze(-1)


class RunningMeanStd:
    """Running mean and std for reward normalization"""
    def __init__(self, epsilon=1e-4):
        self.count = epsilon
        self.mean = 0.0
        self.var = 1.0
        self.std = 1.0

    def update(self, x):
        x = x.astype(np.float64)
        batch_count = x.shape[0]
        batch_mean = x.mean()
        batch_var = x.var()

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + delta ** 2 * self.count * batch_count / total_count
        new_var = m_2 / total_count

        self.count = total_count
        self.mean = new_mean
        self.var = new_var
        self.std = max(self.std, np.sqrt(new_var))

    def normalize(self, x):
        return (x - self.mean) / (self.std + 1e-8)


import numpy as np


class PPO(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        lam=0.95,
        epsilon=0.2,
        c1=0.5,
        c2=0.01,
        batch_size=64,
        n_epochs=10,
        device=None,
        reward_normalize=True,
        gamma_reward_scale=0.99
    ):
        super().__init__()
        self.device = device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.actor_critic = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=lr)

        self.gamma = gamma
        self.lam = lam
        self.epsilon = epsilon
        self.c1 = c1
        self.c2 = c2
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.reward_normalize = reward_normalize
        self.gamma_reward_scale = gamma_reward_scale
        
        # Running statistics for reward normalization
        self.reward_rms = RunningMeanStd()

    def compute_gae(self, rewards, values, dones, next_value):
        advantages = []
        gae = 0.0
        values = values.tolist()

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]

            mask = 1.0 - float(dones[t])
            delta = rewards[t] + self.gamma * next_val * mask - values[t]
            gae = delta + self.gamma * self.lam * mask * gae
            advantages.insert(0, gae)

        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        values_tensor = torch.tensor(values, dtype=torch.float32, device=self.device)
        returns = advantages + values_tensor

        return advantages, returns

    def update(self, states, actions, old_log_probs, rewards, dones, next_state):
        # Normalize rewards using running statistics
        normalized_rewards = np.array(rewards, dtype=np.float64)
        if self.reward_normalize and len(normalized_rewards) > 1:
            # Update running statistics
            self.reward_rms.update(normalized_rewards)
            # Normalize rewards
            normalized_rewards = self.reward_rms.normalize(normalized_rewards)
            # Apply gamma scaling for discounted return consistency
            normalized_rewards = normalized_rewards * self.gamma_reward_scale
            rewards = normalized_rewards.tolist()

        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            _, values = self.actor_critic(states)
            values = values.squeeze(-1)

            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, next_value = self.actor_critic(next_state_tensor)
            next_value = next_value.item()

        advantages, returns = self.compute_gae(
            rewards=rewards,
            values=values.detach().cpu(),
            dones=dones,
            next_value=next_value
        )

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        dataset_size = states.size(0)
        indices = torch.arange(dataset_size, device=self.device)

        for _ in range(self.n_epochs):
            perm = indices[torch.randperm(dataset_size)]

            for start in range(0, dataset_size, self.batch_size):
                end = start + self.batch_size
                batch_idx = perm[start:end]

                batch_states = states[batch_idx]
                batch_actions = actions[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]

                curr_log_probs, entropy, values_pred = self.actor_critic.evaluate_actions(
                    batch_states, batch_actions
                )

                ratio = torch.exp(curr_log_probs - batch_old_log_probs)

                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.epsilon,
                    1.0 + self.epsilon
                ) * batch_advantages

                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = ((batch_returns - values_pred) ** 2).mean()
                entropy_loss = entropy.mean()

                loss = actor_loss + self.c1 * critic_loss - self.c2 * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), max_norm=0.5)
                self.optimizer.step()

    def save(self, path):
        torch.save(self.actor_critic.state_dict(), path)

    def load(self, path):
        self.actor_critic.load_state_dict(torch.load(path, map_location=self.device))
        self.actor_critic.to(self.device)
        self.actor_critic.eval()
