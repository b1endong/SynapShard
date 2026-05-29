# ppo_agent.py - PPO with rollout buffer and clipped objective
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from drl_agent.networks import ActorNetwork, CriticNetwork


@dataclass
class PPOConfig:
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.001
    lr: float = 3e-4
    max_grad_norm: float = 0.5


class RolloutBuffer:
    def __init__(self, n_steps: int, dim_state: int, num_actions: int) -> None:
        self.n_steps = n_steps
        self.dim_state = dim_state
        self.num_actions = num_actions
        self.pos = 0
        self._allocate()

    def _allocate(self) -> None:
        n, d, a = self.n_steps, self.dim_state, self.num_actions
        self.states = np.zeros((n, d), dtype=np.float32)
        self.actions = np.zeros(n, dtype=np.int64)
        self.rewards = np.zeros(n, dtype=np.float32)
        self.dones = np.zeros(n, dtype=np.float32)
        self.log_probs = np.zeros(n, dtype=np.float32)
        self.values = np.zeros(n, dtype=np.float32)
        self.action_masks = np.zeros((n, a), dtype=np.float32)
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        done: bool,
        log_prob: float,
        value: float,
        action_mask: np.ndarray,
    ) -> None:
        idx = self.pos
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = float(done)
        self.log_probs[idx] = log_prob
        self.values[idx] = value
        self.action_masks[idx] = action_mask
        self.pos += 1

    @property
    def full(self) -> bool:
        return self.pos >= self.n_steps

    def reset(self) -> None:
        self.pos = 0
        self._allocate()

    def compute_gae(
        self,
        last_value: float,
        last_done: bool,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        # GAE (Schulman 2016)
        n = self.n_steps
        self.advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value = last_value
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_value = self.values[t + 1]

            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int, device: torch.device):
        assert self.advantages is not None, "call compute_gae() first"
        indices = np.arange(self.n_steps)
        np.random.shuffle(indices)

        for start in range(0, self.n_steps, batch_size):
            end = start + batch_size
            mb_idx = indices[start:end]

            yield {
                "states": torch.tensor(self.states[mb_idx], device=device),
                "actions": torch.tensor(self.actions[mb_idx], device=device),
                "old_log_probs": torch.tensor(
                    self.log_probs[mb_idx], device=device
                ),
                "advantages": torch.tensor(
                    self.advantages[mb_idx], device=device
                ),
                "returns": torch.tensor(self.returns[mb_idx], device=device),
                "action_masks": torch.tensor(
                    self.action_masks[mb_idx], device=device
                ),
            }


class PPOAgent:
    def __init__(
        self,
        dim_state: int,
        num_actions: int,
        cfg: PPOConfig | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.cfg = cfg or PPOConfig()
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.actor = ActorNetwork(dim_state, num_actions).to(self.device)
        self.critic = CriticNetwork(dim_state).to(self.device)

        self.actor_optim = torch.optim.Adam(
            self.actor.parameters(), lr=self.cfg.lr
        )
        self.critic_optim = torch.optim.Adam(
            self.critic.parameters(), lr=self.cfg.lr
        )

        self.buffer = RolloutBuffer(self.cfg.n_steps, dim_state, num_actions)

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        action_mask: np.ndarray,
    ) -> tuple[int, float, float]:
        # returns (action, log_prob, value)
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        m = torch.tensor(action_mask, dtype=torch.float32, device=self.device).unsqueeze(0)

        dist: Categorical = self.actor(s, m)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        value = self.critic(s)

        return action.item(), log_prob.item(), value.item()

    @torch.no_grad()
    def get_value(self, state: np.ndarray) -> float:
        s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.critic(s).item()

    def update(self) -> dict[str, float]:
        # PPO-Clip update
        cfg = self.cfg

        last_state = self.buffer.states[self.buffer.pos - 1]
        last_done = bool(self.buffer.dones[self.buffer.pos - 1])
        last_value = self.get_value(last_state)
        self.buffer.compute_gae(last_value, last_done, cfg.gamma, cfg.gae_lambda)

        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        total_approx_kl = 0.0
        n_updates = 0

        for _epoch in range(cfg.n_epochs):
            for batch in self.buffer.get_batches(cfg.batch_size, self.device):
                states = batch["states"]
                actions = batch["actions"]
                old_log_probs = batch["old_log_probs"]
                advantages = batch["advantages"]
                returns = batch["returns"]
                action_masks = batch["action_masks"]

                # normalize advantages
                advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )

                dist: Categorical = self.actor(states, action_masks)
                new_log_probs = dist.log_prob(actions)
                entropy = dist.entropy().mean()

                # clipped surrogate
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
                    * advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()
                actor_loss = actor_loss - cfg.ent_coef * entropy

                # critic loss
                values_new = self.critic(states)
                critic_loss = nn.functional.mse_loss(values_new, returns)

                self.actor_optim.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actor.parameters(), cfg.max_grad_norm
                )
                self.actor_optim.step()

                self.critic_optim.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.critic.parameters(), cfg.max_grad_norm
                )
                self.critic_optim.step()

                with torch.no_grad():
                    approx_kl = (old_log_probs - new_log_probs).mean().item()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                total_approx_kl += approx_kl
                n_updates += 1

        self.buffer.reset()

        return {
            "actor_loss": total_actor_loss / n_updates,
            "critic_loss": total_critic_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "approx_kl": total_approx_kl / n_updates,
        }

    def save(self, path: str) -> None:
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optim": self.actor_optim.state_dict(),
                "critic_optim": self.critic_optim.state_dict(),
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])

    def eval_mode(self) -> None:
        self.actor.eval()
        self.critic.eval()

    def train_mode(self) -> None:
        self.actor.train()
        self.critic.train()
