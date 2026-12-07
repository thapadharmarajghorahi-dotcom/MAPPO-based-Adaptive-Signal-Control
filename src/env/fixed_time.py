"""
Baseline 1 — Fixed-time traffic signal control (RESCO native schedule).

Uses SUMO's fixed signal program defined in grid4x4.net.xml (fixed_ts=True:
10 s green + 3 s yellow per phase) and evaluates across multiple seeds via the
shared evaluation harness.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.harness.eval_runner import evaluate_controller  # noqa: E402


def fixed_time_action(obs: dict, infos: dict, env) -> dict:
    """Dummy action dict; fixed_ts=True follows the net.xml signal plan."""
    return {agent: 0 for agent in env.agents}


def main():
    parser = argparse.ArgumentParser(description="Evaluate Fixed-Time RESCO baseline on grid4x4.")
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--scale", type=float, default=1.0, help="Traffic demand multiplier.")
    parser.add_argument("--gui", action="store_true", help="Launch SUMO-GUI to visualize Fixed-Time.")
    args = parser.parse_args()

    evaluate_controller(
        name="fixedtime",
        action_fn=fixed_time_action,
        seeds=tuple(args.seeds),
        num_seconds=args.num_seconds,
        delta_time=args.delta_time,
        reward_fn="diff-waiting-time",
        fixed_ts=True,
        use_gui=args.gui,
        scale=args.scale,
        save_outputs=(not args.gui and args.scale == 1.0),
    )


if __name__ == "__main__":
    main()
