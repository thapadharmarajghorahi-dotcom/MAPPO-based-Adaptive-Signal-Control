"""Shared training and evaluation loop for IPPO and MAPPO on RESCO grid4x4."""

import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import CHECKPOINT_DIR, OUTPUT_DIR  # noqa: E402
from src.algorithms.common import (  # noqa: E402
    ActorNet,
    CriticNet,
    RolloutBuffer,
    RunningMeanStd,
    build_critic_obs,
    critic_obs_dimension,
    ppo_update,
)
from src.env.make_env import get_grid4x4_neighbors, get_sumo_env, make_grid4x4_env  # noqa: E402
from src.harness.eval_runner import evaluate_controller  # noqa: E402


def train_on_policy(
    algo_name: str,
    critic_mode: str,
    episodes: int = 25,
    num_seconds: int = 3600,
    delta_time: int = 5,
    rollout_steps: int = 180,
    hidden_dim: int = 128,
    actor_lr: float = 3e-4,
    critic_lr: float = 5e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    ppo_epochs: int = 4,
    num_minibatches: int = 4,
    seed: int = 42,
    train_scales: tuple[float, ...] = (1.0,),
    reward_fn: str = "diff-waiting-time",
) -> Path:
    """Train a parameter-shared actor + critic (IPPO or MAPPO) on grid4x4."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    first_scale = float(train_scales[0])
    env = make_grid4x4_env(
        seed=seed,
        num_seconds=num_seconds,
        delta_time=delta_time,
        reward_fn=reward_fn,
        fixed_ts=False,
        use_gui=False,
        sumo_warnings=False,
        scale=first_scale,
    )
    obs_dict, _ = env.reset(seed=seed)
    agent_ids = list(env.agents)
    n_agents = len(agent_ids)
    obs_dim = int(env.observation_space(agent_ids[0]).shape[0])
    act_dim = int(env.action_space(agent_ids[0]).n)
    neighbors_map = get_grid4x4_neighbors(agent_ids)
    c_obs_dim = critic_obs_dimension(obs_dim, n_agents, critic_mode)

    actor = ActorNet(obs_dim=obs_dim, n_agents=n_agents, act_dim=act_dim, hidden_dim=hidden_dim)
    critic = CriticNet(critic_obs_dim=c_obs_dim, hidden_dim=hidden_dim)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr, eps=1e-5)

    obs_rms = RunningMeanStd(shape=(obs_dim,))
    buffer = RolloutBuffer()
    agent_idx_arr = np.arange(n_agents, dtype=np.int64)
    agent_idx_tensor = torch.as_tensor(agent_idx_arr, dtype=torch.long)

    train_rows = []
    best_eval_wait = float("inf")
    ckpt_path = CHECKPOINT_DIR / f"{algo_name}_grid4x4.pt"

    def normalize_dict(raw_obs: dict[str, np.ndarray], update: bool) -> tuple[dict[str, np.ndarray], np.ndarray]:
        stacked = np.stack([raw_obs[a] for a in agent_ids], axis=0).astype(np.float32)
        if update:
            obs_rms.update(stacked)
        norm_arr = obs_rms.normalize(stacked)
        return {aid: norm_arr[i] for i, aid in enumerate(agent_ids)}, norm_arr

    sumo_env = get_sumo_env(env)
    for ep in range(1, episodes + 1):
        ep_t0 = time.perf_counter()
        ep_scale = float(train_scales[(ep - 1) % len(train_scales)])
        if ep > 1:
            sumo_env.additional_sumo_cmd = f"--scale {ep_scale}" if ep_scale != 1.0 else None
            obs_dict, _ = env.reset(seed=seed + ep - 1)

        ep_rewards = []
        ep_waits = []
        ep_stopped = []
        ep_losses = []
        steps_in_rollout = 0

        while env.agents:
            norm_obs_dict, obs_arr = normalize_dict(obs_dict, update=True)
            c_obs_arr = build_critic_obs(norm_obs_dict, agent_ids, neighbors_map, critic_mode)

            with torch.no_grad():
                obs_t = torch.as_tensor(obs_arr, dtype=torch.float32)
                c_obs_t = torch.as_tensor(c_obs_arr, dtype=torch.float32)
                dist = actor(obs_t, agent_idx_tensor)
                act_t = dist.sample()
                lp_t = dist.log_prob(act_t)
                val_t = critic(c_obs_t)

            actions_np = act_t.numpy()
            actions_dict = {aid: int(actions_np[i]) for i, aid in enumerate(agent_ids)}

            next_obs_dict, rewards_dict, terms, truncs, infos = env.step(actions_dict)

            done_flag = any(terms.values()) or any(truncs.values())
            rewards_np = np.array([rewards_dict[a] for a in agent_ids], dtype=np.float32)
            dones_np = np.full(n_agents, 1.0 if done_flag else 0.0, dtype=np.float32)

            buffer.add(
                obs=obs_arr,
                critic_obs=c_obs_arr,
                actions=actions_np,
                log_probs=lp_t.numpy(),
                rewards=rewards_np,
                dones=dones_np,
                values=val_t.numpy(),
                agent_ids=agent_idx_arr,
            )

            first_info = infos[agent_ids[0]]
            ep_rewards.append(float(rewards_np.mean()))
            ep_waits.append(float(first_info["system_mean_waiting_time"]))
            ep_stopped.append(float(first_info["system_total_stopped"]))

            obs_dict = next_obs_dict
            steps_in_rollout += 1

            if steps_in_rollout >= rollout_steps or done_flag:
                if done_flag:
                    last_values = np.zeros(n_agents, dtype=np.float32)
                else:
                    next_norm_dict, _ = normalize_dict(obs_dict, update=False)
                    next_c_obs = build_critic_obs(next_norm_dict, agent_ids, neighbors_map, critic_mode)
                    with torch.no_grad():
                        last_values = critic(torch.as_tensor(next_c_obs, dtype=torch.float32)).numpy()

                buffer.compute_gae(last_values=last_values, gamma=gamma, gae_lambda=gae_lambda)
                stats = ppo_update(
                    actor=actor,
                    critic=critic,
                    actor_opt=actor_opt,
                    critic_opt=critic_opt,
                    buffer=buffer,
                    clip_eps=clip_eps,
                    vf_coef=vf_coef,
                    ent_coef=ent_coef,
                    ppo_epochs=ppo_epochs,
                    num_minibatches=num_minibatches,
                )
                ep_losses.append(stats)
                steps_in_rollout = 0

            if done_flag:
                break

        ep_dt = time.perf_counter() - ep_t0
        mean_wait = float(np.mean(ep_waits))
        mean_stopped = float(np.mean(ep_stopped))
        cum_rew = float(np.sum(ep_rewards))
        mean_ploss = float(np.mean([x["policy_loss"] for x in ep_losses]))
        mean_vloss = float(np.mean([x["value_loss"] for x in ep_losses]))
        mean_ent = float(np.mean([x["entropy"] for x in ep_losses]))

        train_rows.append({
            "episode": ep,
            "scale": ep_scale,
            "avg_waiting_time": round(mean_wait, 4),
            "avg_stopped": round(mean_stopped, 4),
            "cumulative_mean_reward": round(cum_rew, 4),
            "policy_loss": round(mean_ploss, 6),
            "value_loss": round(mean_vloss, 6),
            "entropy": round(mean_ent, 4),
            "elapsed_s": round(ep_dt, 2),
        })

        # Save latest and track best episode wait
        payload = {
            "algo": algo_name,
            "critic_mode": critic_mode,
            "reward_fn": reward_fn,
            "train_scales": list(train_scales),
            "obs_dim": obs_dim,
            "n_agents": n_agents,
            "act_dim": act_dim,
            "hidden_dim": hidden_dim,
            "agent_ids": agent_ids,
            "actor_state": actor.state_dict(),
            "critic_state": critic.state_dict(),
            "obs_rms": obs_rms.state_dict(),
        }
        torch.save(payload, ckpt_path)
        if mean_wait < best_eval_wait:
            best_eval_wait = mean_wait
            torch.save(payload, CHECKPOINT_DIR / f"{algo_name}_grid4x4_best.pt")

        print(
            f"[{algo_name} ep {ep:02d}/{episodes} | {ep_scale:.1f}x] wait={mean_wait:.2f}s | "
            f"stopped={mean_stopped:.2f} | cum_rew={cum_rew:.3f} | "
            f"ent={mean_ent:.3f} | dt={ep_dt:.1f}s"
        )

    env.close()

    log_path = OUTPUT_DIR / f"train_{algo_name}_grid4x4.csv"
    with log_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(train_rows[0].keys()))
        writer.writeheader()
        writer.writerows(train_rows)
    print(f"Saved training log -> {log_path} and checkpoint -> {ckpt_path}")
    return ckpt_path


def evaluate_checkpoint(
    algo_name: str,
    ckpt_path: Path,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    num_seconds: int = 3600,
    delta_time: int = 5,
    use_gui: bool = False,
    scale: float = 1.0,
    save_outputs: bool = True,
) -> dict:
    """Evaluate a trained actor deterministically (CTDE: critic discarded)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = ActorNet(
        obs_dim=ckpt["obs_dim"],
        n_agents=ckpt["n_agents"],
        act_dim=ckpt["act_dim"],
        hidden_dim=ckpt["hidden_dim"],
    )
    actor.load_state_dict(ckpt["actor_state"])
    actor.eval()

    obs_rms = RunningMeanStd(shape=(ckpt["obs_dim"],))
    obs_rms.load_state_dict(ckpt["obs_rms"])

    agent_ids = ckpt["agent_ids"]
    agent_idx_t = torch.arange(len(agent_ids), dtype=torch.long)

    def action_fn(obs: dict, infos: dict, env) -> dict:
        arr = np.stack([obs[a] for a in agent_ids], axis=0).astype(np.float32)
        norm_arr = obs_rms.normalize(arr)
        with torch.no_grad():
            dist = actor(torch.as_tensor(norm_arr, dtype=torch.float32), agent_idx_t)
            greedy = torch.argmax(dist.logits, dim=-1).numpy()
        return {aid: int(greedy[i]) for i, aid in enumerate(agent_ids)}

    return evaluate_controller(
        name=algo_name,
        action_fn=action_fn,
        seeds=seeds,
        num_seconds=num_seconds,
        delta_time=delta_time,
        reward_fn=ckpt.get("reward_fn", "diff-waiting-time"),
        fixed_ts=False,
        use_gui=use_gui,
        scale=scale,
        save_outputs=save_outputs,
    )
