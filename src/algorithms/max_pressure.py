"""
Baseline 2 — Max-Pressure adaptive traffic signal control (Varaiya 2013).

For each intersection, precomputes the unique (in_lane, out_lane) movement pairs
activated with green ('G'/'g') by each green phase, then at every step selects
the green phase maximizing sum(halting(in_lane) - halting(out_lane)).
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.env.make_env import get_sumo_env  # noqa: E402
from src.harness.eval_runner import evaluate_controller  # noqa: E402


class MaxPressureController:
    """Stateful helper that caches phase-to-movement maps per episode reset."""

    def __init__(self):
        self.phase_movements: dict[str, list[list[tuple[str, str]]]] = {}

    def on_reset(self, env, obs: dict, infos: dict):
        sumo_env = get_sumo_env(env)
        self.phase_movements = {}
        for ts_id, ts in sumo_env.traffic_signals.items():
            controlled_links = ts.sumo.trafficlight.getControlledLinks(ts.id)
            movements_by_phase: list[list[tuple[str, str]]] = []
            for phase in ts.green_phases:
                pairs: set[tuple[str, str]] = set()
                for idx, ch in enumerate(phase.state):
                    if ch in ("G", "g") and idx < len(controlled_links):
                        for link in controlled_links[idx]:
                            in_lane, out_lane = link[0], link[1]
                            pairs.add((in_lane, out_lane))
                movements_by_phase.append(sorted(pairs))
            self.phase_movements[ts_id] = movements_by_phase

    def act(self, obs: dict, infos: dict, env) -> dict:
        sumo_env = get_sumo_env(env)
        actions = {}
        lane_halting_cache: dict[str, int] = {}

        def halting(lane_id: str) -> int:
            if lane_id not in lane_halting_cache:
                lane_halting_cache[lane_id] = int(
                    sumo_env.sumo.lane.getLastStepHaltingNumber(lane_id)
                )
            return lane_halting_cache[lane_id]

        for ts_id in env.agents:
            phases = self.phase_movements[ts_id]
            best_phase = 0
            best_pressure = float("-inf")
            for p_idx, pairs in enumerate(phases):
                pressure = sum(halting(in_l) - halting(out_l) for in_l, out_l in pairs)
                if pressure > best_pressure:
                    best_pressure = pressure
                    best_phase = p_idx
            actions[ts_id] = best_phase
        return actions


def main():
    parser = argparse.ArgumentParser(description="Evaluate Max-Pressure baseline on grid4x4.")
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--delta-time", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    ctrl = MaxPressureController()
    evaluate_controller(
        name="max_pressure",
        action_fn=ctrl.act,
        seeds=tuple(args.seeds),
        num_seconds=args.num_seconds,
        delta_time=args.delta_time,
        reward_fn="diff-waiting-time",
        fixed_ts=False,
        reset_hook=ctrl.on_reset,
    )


if __name__ == "__main__":
    main()
