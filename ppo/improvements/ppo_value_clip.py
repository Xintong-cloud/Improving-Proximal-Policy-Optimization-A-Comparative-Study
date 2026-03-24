"""
PPO with Separate Value Network and Value Clipping
Improvement: Separate value network (not shared) with clipping on value function
to prevent catastrophic updates to the critic. This is the 'PPO-Clip' variant
from the original paper with value clipping.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


class ActorCriticSeparate(nn.Module):
    """Actor-Critic with separate value network (not shared backbone)"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()

        # Actor: policy network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )

        # Critic: separate value network with its own backbone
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


class PPO(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        lr_critic=None,
        gamma=0.99,
        lam=0.95,
        epsilon=0.2,
        c1=0.5,
        c2=0.01,
        batch_size=64,
        n_epochs=10,
        device=None,
        use_value_clip=True,
        value_clip_eps=0.2
    ):
        super().__init__()
        self.device = device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.actor_critic = ActorCriticSeparate(state_dim, action_dim).to(self.device)
        
        # Separate optimizers for actor and critic
        lr_c = lr_critic if lr_critic is not None else lr
        self.actor_optimizer = optim.Adam(self.actor_critic.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.actor_critic.critic.parameters(), lr=lr_c)

        self.gamma = gamma
        self.lam = lam
        self.epsilon = epsilon
        self.c1 = c1
        self.c2 = c2
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.use_value_clip = use_value_clip
        self.value_clip_eps = value_clip_eps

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
        states = torch.tensor(states, dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            _, values_old = self.actor_critic(states)
            values_old = values_old.squeeze(-1)

            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, next_value = self.actor_critic(next_state_tensor)
            next_value = next_value.item()

        advantages, returns = self.compute_gae(
            rewards=rewards,
            values=values_old.detach().cpu(),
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
                batch_values_old = values_old[batch_idx]

                # Policy update (actor)
                curr_log_probs, entropy, _ = self.actor_critic.evaluate_actions(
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
                entropy_loss = entropy.mean()

                actor_loss_total = actor_loss - self.c2 * entropy_loss

                self.actor_optimizer.zero_grad()
                actor_loss_total.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), max_norm=0.5)
                self.actor_optimizer.step()

                # Value update (critic) with optional clipping
                _, _, values_pred = self.actor_critic.evaluate_actions(
                    batch_states, batch_actions
                )

                if self.use_value_clip:
                    values_clipped = batch_values_old + torch.clamp(
                        values_pred - batch_values_old,
                        -self.value_clip_eps,
                        self.value_clip_eps
                    )
                    # Use the less-clipped value for the loss
                    v1 = (batch_returns - values_pred) ** 2
                    v2 = (batch_returns - values_clipped) ** 2
                    critic_loss = torch.max(v1, v2).mean()
                else:
                    critic_loss = ((batch_returns - values_pred) ** 2).mean()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(), max_norm=0.5)
                self.critic_optimizer.step()

    def save(self, path):
        torch.save(self.actor_critic.state_dict(), path)

    def load(self, path):
        self.actor_critic.load_state_dict(torch.load(path, map_location=self.device))
        self.actor_critic.to(self.device)
        self.actor_critic.eval()
