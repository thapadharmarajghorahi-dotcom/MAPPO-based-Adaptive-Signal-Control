"""
Proposed Method — Multi-Agent PPO (MAPPO) with CTDE on RESCO grid4x4.

Uses a parameter-shared decentralized actor conditioned on local observations
and a centralized critic conditioned on neighbor-augmented (default) or full
global observations during training; the critic is discarded at evaluation time.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import CHECKPOINT_DIR  # noqa: E402
from src.algorithms.trainer import evaluate_checkpoint, train_on_policy  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate MAPPO (CTDE) on RESCO grid4x4.")
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--rollout-steps", type=int, default=180)
    parser.add_argument("--critic-mode", choices=["neighbor", "global"], default="neighbor")
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--train-scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--reward-fn", type=str, default="diff-waiting-time")
    parser.add_argument("--algo-name", type=str, default="mappo")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--eval-scale", type=float, default=1.0, help="Traffic demand multiplier during evaluation/GUI.")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--gui", action="store_true", help="Launch SUMO-GUI to visualize the trained policy.")
    args = parser.parse_args()

    ckpt_path = CHECKPOINT_DIR / f"{args.algo_name}_grid4x4.pt"
    if not args.eval_only:
        ckpt_path = train_on_policy(
            algo_name=args.algo_name,
            critic_mode=args.critic_mode,
            episodes=args.episodes,
            num_seconds=args.num_seconds,
            delta_time=args.delta_time,
            rollout_steps=args.rollout_steps,
            seed=args.train_seed,
            train_scales=tuple(args.train_scales),
            reward_fn=args.reward_fn,
        )

    if not args.skip_eval:
        evaluate_checkpoint(
            algo_name=args.algo_name,
            ckpt_path=ckpt_path,
            seeds=tuple(args.eval_seeds),
            num_seconds=args.num_seconds,
            delta_time=args.delta_time,
            use_gui=args.gui,
            scale=args.eval_scale,
            save_outputs=(not args.gui and args.eval_scale == 1.0),
        )


if __name__ == "__main__":
    main()
