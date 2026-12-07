"""Shared multi-seed evaluation harness for traffic signal controllers."""

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import OUTPUT_DIR  # noqa: E402
from src.env.make_env import make_grid4x4_env, parse_tripinfo  # noqa: E402


def _mean_std(vals: list[float]) -> tuple[float, float]:
    clean = [v for v in vals if not math.isnan(v)]
    if not clean:
        return float("nan"), float("nan")
    mean = statistics.mean(clean)
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return mean, std


def evaluate_controller(
    name: str,
    action_fn: Callable[[dict, dict, object], dict],
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    num_seconds: int = 3600,
    delta_time: int = 5,
    reward_fn: str = "diff-waiting-time",
    fixed_ts: bool = False,
    reset_hook: Callable[[object, dict, dict], None] | None = None,
    use_gui: bool = False,
    scale: float = 1.0,
    save_outputs: bool = True,
) -> dict:
    """Evaluate a controller across multiple seeds and persist CSV + JSON summaries."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_seed = []

    for seed in seeds:
        trip_rel = None if use_gui else f"outputs/tripinfo_{name}_s{scale}_seed{seed}.xml"
        trip_path = (PROJECT_ROOT / trip_rel) if trip_rel is not None else None
        if trip_path is not None and trip_path.exists():
            trip_path.unlink()

        env = make_grid4x4_env(
            seed=seed,
            num_seconds=num_seconds,
            delta_time=delta_time,
            reward_fn=reward_fn,
            fixed_ts=fixed_ts,
            use_gui=use_gui,
            tripinfo_relpath=trip_rel,
            sumo_warnings=False,
            scale=scale,
        )
        obs, infos = env.reset(seed=seed)
        if reset_hook is not None:
            reset_hook(env, obs, infos)

        first = env.agents[0]
        rows = []
        step = 0

        while env.agents:
            actions = action_fn(obs, infos, env)
            obs, rewards, terminations, truncations, infos = env.step(actions)
            step += 1

            info = infos[first]
            rows.append({
                "step": step,
                "sim_time_s": step * delta_time,
                "system_mean_waiting_time": float(info["system_mean_waiting_time"]),
                "system_total_stopped": int(info["system_total_stopped"]),
                "system_mean_speed": float(info["system_mean_speed"]),
                "system_total_arrived": int(info["system_total_arrived"]),
                "system_total_departed": int(info["system_total_departed"]),
                "mean_reward": float(sum(rewards.values()) / len(rewards)),
            })

            if terminations.get(first, False) or truncations.get(first, False):
                break

        env.close()

        trip_stats = (
            parse_tripinfo(trip_path)
            if trip_path is not None
            else {"completed_trips": 0, "mean_travel_time": float("nan"), "tripinfo_mean_waiting_time": float("nan")}
        )
        if trip_path is not None and trip_path.exists():
            trip_path.unlink()

        if not use_gui and save_outputs:
            csv_path = OUTPUT_DIR / f"{name}_grid4x4_seed{seed}.csv"
            try:
                with csv_path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)
            except PermissionError:
                fallback_path = OUTPUT_DIR / f"{name}_grid4x4_seed{seed}_{num_seconds}s.csv"
                print(f"[warn] {csv_path} is locked; writing to {fallback_path} instead.")
                with fallback_path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(rows)

        n_rows = len(rows)
        seed_summary = {
            "seed": int(seed),
            "steps": step,
            "avg_waiting_time": sum(r["system_mean_waiting_time"] for r in rows) / n_rows,
            "avg_stopped": sum(r["system_total_stopped"] for r in rows) / n_rows,
            "avg_speed": sum(r["system_mean_speed"] for r in rows) / n_rows,
            "arrived_total": int(rows[-1]["system_total_arrived"]),
            "departed_total": int(rows[-1]["system_total_departed"]),
            "cumulative_mean_reward": sum(r["mean_reward"] for r in rows),
            "mean_travel_time": float(trip_stats["mean_travel_time"]),
            "completed_trips": int(trip_stats["completed_trips"]),
            "tripinfo_mean_waiting_time": float(trip_stats["tripinfo_mean_waiting_time"]),
        }
        per_seed.append(seed_summary)
        print(
            f"[{name} | seed {seed}] wait={seed_summary['avg_waiting_time']:.2f}s | "
            f"stopped={seed_summary['avg_stopped']:.2f} | "
            f"speed={seed_summary['avg_speed']:.2f}m/s | "
            f"travel={seed_summary['mean_travel_time']:.2f}s | "
            f"arrived={seed_summary['arrived_total']}/{seed_summary['departed_total']} | "
            f"cum_rew={seed_summary['cumulative_mean_reward']:.3f}"
        )

    agg_keys = [
        "avg_waiting_time",
        "avg_stopped",
        "avg_speed",
        "mean_travel_time",
        "arrived_total",
        "departed_total",
        "completed_trips",
        "cumulative_mean_reward",
        "tripinfo_mean_waiting_time",
    ]
    aggregate = {}
    for k in agg_keys:
        m, s = _mean_std([float(item[k]) for item in per_seed])
        aggregate[k] = {"mean": m, "std": s}

    summary = {
        "controller": name,
        "grid": "grid4x4",
        "scale": float(scale),
        "num_seconds": num_seconds,
        "delta_time": delta_time,
        "reward_fn": reward_fn,
        "seeds": list(seeds),
        "per_seed": per_seed,
        "aggregate": aggregate,
    }

    if not use_gui and save_outputs:
        summary_path = OUTPUT_DIR / f"summary_{name}.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved summary -> {summary_path}")
    return summary
