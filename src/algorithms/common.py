"""Shared on-policy neural networks, normalizer, rollout buffer, and PPO update."""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class RunningMeanStd:
    """Online Welford running mean/variance normalizer for observations."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4, clip: float = 10.0):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
        self.clip = clip

    def update(self, x: np.ndarray):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = arr.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        normed = (arr - self.mean.astype(np.float32)) / np.sqrt(self.var.astype(np.float32) + 1e-8)
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
            "clip": float(self.clip),
        }

    def load_state_dict(self, state: dict):
        self.mean = np.array(state["mean"], dtype=np.float64)
        self.var = np.array(state["var"], dtype=np.float64)
        self.count = float(state["count"])
        self.clip = float(state.get("clip", self.clip))


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ActorNet(nn.Module):
    """Parameter-shared decentralized actor conditioned on [obs, agent_one_hot]."""

    def __init__(self, obs_dim: int, n_agents: int, act_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.n_agents = n_agents
        in_dim = obs_dim + n_agents
        self.fc1 = _ortho_init(nn.Linear(in_dim, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = _ortho_init(nn.Linear(hidden_dim, act_dim), gain=0.01)

    def forward(self, obs: torch.Tensor, agent_ids: torch.Tensor) -> Categorical:
        one_hot = F.one_hot(agent_ids.long(), num_classes=self.n_agents).float()
        x = torch.cat([obs, one_hot], dim=-1)
        x = torch.tanh(self.ln1(self.fc1(x)))
        x = torch.tanh(self.ln2(self.fc2(x)))
        logits = self.head(x)
        return Categorical(logits=logits)


class CriticNet(nn.Module):
    """Value network (local for IPPO, neighbor/global for CTDE MAPPO)."""

    def __init__(self, critic_obs_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.fc1 = _ortho_init(nn.Linear(critic_obs_dim, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head = _ortho_init(nn.Linear(hidden_dim, 1), gain=1.0)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.ln1(self.fc1(critic_obs)))
        x = torch.tanh(self.ln2(self.fc2(x)))
        return self.head(x).squeeze(-1)


def critic_obs_dimension(obs_dim: int, n_agents: int, mode: str) -> int:
    if mode == "local":
        return obs_dim + n_agents
    if mode == "neighbor":
        return 5 * obs_dim + n_agents
    if mode == "global":
        return n_agents * obs_dim + n_agents
    raise ValueError(f"Unknown critic mode: {mode}")


def build_critic_obs(
    obs_dict: dict[str, np.ndarray],
    agent_ids: list[str],
    neighbors_map: dict[str, list[str | None]],
    mode: str,
) -> np.ndarray:
    """Build (N, critic_obs_dim) array for local, neighbor, or global critic modes."""
    n_agents = len(agent_ids)
    obs_dim = len(obs_dict[agent_ids[0]])
    zero_obs = np.zeros(obs_dim, dtype=np.float32)

    if mode == "global":
        global_vec = np.concatenate([obs_dict[a] for a in agent_ids], axis=0)

    rows = []
    for idx, aid in enumerate(agent_ids):
        one_hot = np.zeros(n_agents, dtype=np.float32)
        one_hot[idx] = 1.0

        if mode == "local":
            feat = np.concatenate([obs_dict[aid], one_hot], axis=0)
        elif mode == "neighbor":
            nbr_vecs = [
                obs_dict[n] if n is not None else zero_obs
                for n in neighbors_map[aid]
            ]
            feat = np.concatenate([obs_dict[aid], *nbr_vecs, one_hot], axis=0)
        elif mode == "global":
            feat = np.concatenate([global_vec, one_hot], axis=0)
        else:
            raise ValueError(f"Unknown critic mode: {mode}")
        rows.append(feat)

    return np.stack(rows, axis=0).astype(np.float32)


class RolloutBuffer:
    """Strictly on-policy rollout buffer cleared after every PPO update."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.obs: list[np.ndarray] = []
        self.critic_obs: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[np.ndarray] = []
        self.rewards: list[np.ndarray] = []
        self.dones: list[np.ndarray] = []
        self.values: list[np.ndarray] = []
        self.agent_ids: list[np.ndarray] = []
        self.advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None

    def add(
        self,
        obs: np.ndarray,
        critic_obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
        agent_ids: np.ndarray,
    ):
        self.obs.append(obs)
        self.critic_obs.append(critic_obs)
        self.actions.append(actions)
        self.log_probs.append(log_probs)
        self.rewards.append(rewards)
        self.dones.append(dones)
        self.values.append(values)
        self.agent_ids.append(agent_ids)

    def compute_gae(
        self,
        last_values: np.ndarray,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ):
        rewards = np.stack(self.rewards, axis=0)   # (T, N)
        dones = np.stack(self.dones, axis=0)       # (T, N)
        values = np.stack(self.values, axis=0)     # (T, N)
        t_len, n_agents = rewards.shape

        advantages = np.zeros((t_len, n_agents), dtype=np.float32)
        last_gae = np.zeros(n_agents, dtype=np.float32)
        for t in reversed(range(t_len)):
            next_val = last_values if t == t_len - 1 else values[t + 1]
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + gamma * next_val * non_terminal - values[t]
            last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
            advantages[t] = last_gae

        self.advantages = advantages
        self.returns = advantages + values

    def iter_minibatches(self, num_minibatches: int = 4):
        assert self.advantages is not None and self.returns is not None
        obs = torch.as_tensor(np.concatenate(self.obs, axis=0), dtype=torch.float32)
        c_obs = torch.as_tensor(np.concatenate(self.critic_obs, axis=0), dtype=torch.float32)
        actions = torch.as_tensor(np.concatenate(self.actions, axis=0), dtype=torch.long)
        old_log_probs = torch.as_tensor(np.concatenate(self.log_probs, axis=0), dtype=torch.float32)
        old_values = torch.as_tensor(np.concatenate(self.values, axis=0), dtype=torch.float32)
        agent_ids = torch.as_tensor(np.concatenate(self.agent_ids, axis=0), dtype=torch.long)

        adv = self.advantages.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        advantages = torch.as_tensor(adv, dtype=torch.float32)
        returns = torch.as_tensor(self.returns.reshape(-1), dtype=torch.float32)

        total = obs.shape[0]
        perm = torch.randperm(total)
        batch_size = max(1, total // num_minibatches)

        for start in range(0, total, batch_size):
            idx = perm[start : start + batch_size]
            yield (
                obs[idx],
                c_obs[idx],
                actions[idx],
                old_log_probs[idx],
                old_values[idx],
                returns[idx],
                advantages[idx],
                agent_ids[idx],
            )


def ppo_update(
    actor: ActorNet,
    critic: CriticNet,
    actor_opt: torch.optim.Optimizer,
    critic_opt: torch.optim.Optimizer,
    buffer: RolloutBuffer,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    max_grad_norm: float = 0.5,
    ppo_epochs: int = 4,
    num_minibatches: int = 4,
) -> dict[str, float]:
    """Perform on-policy clipped PPO updates and clear the rollout buffer."""
    p_losses, v_losses, entropies, kls = [], [], [], []

    for _ in range(ppo_epochs):
        for (
            b_obs,
            b_c_obs,
            b_actions,
            b_old_lp,
            b_old_val,
            b_returns,
            b_adv,
            b_aids,
        ) in buffer.iter_minibatches(num_minibatches=num_minibatches):
            dist = actor(b_obs, b_aids)
            new_lp = dist.log_prob(b_actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_lp - b_old_lp)
            surr1 = ratio * b_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * b_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            values = critic(b_c_obs)
            v_clipped = b_old_val + torch.clamp(values - b_old_val, -clip_eps, clip_eps)
            v_loss_unclipped = (values - b_returns).pow(2)
            v_loss_clipped = (v_clipped - b_returns).pow(2)
            value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

            actor_opt.zero_grad()
            (policy_loss - ent_coef * entropy).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            actor_opt.step()

            critic_opt.zero_grad()
            (vf_coef * value_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            critic_opt.step()

            with torch.no_grad():
                approx_kl = (b_old_lp - new_lp).mean().item()
            p_losses.append(policy_loss.item())
            v_losses.append(value_loss.item())
            entropies.append(entropy.item())
            kls.append(approx_kl)

    buffer.clear()
    return {
        "policy_loss": float(np.mean(p_losses)),
        "value_loss": float(np.mean(v_losses)),
        "entropy": float(np.mean(entropies)),
        "approx_kl": float(np.mean(kls)),
    }
