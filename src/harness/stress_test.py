"""Heavy traffic demand stress test across SUMO --scale multipliers."""

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import CHECKPOINT_DIR, OUTPUT_DIR  # noqa: E402
from src.algorithms.max_pressure import MaxPressureController  # noqa: E402
from src.algorithms.trainer import evaluate_checkpoint  # noqa: E402
from src.env.fixed_time import fixed_time_action  # noqa: E402
from src.harness.eval_runner import evaluate_controller  # noqa: E402

DISPLAY = {
    "fixedtime": "Fixed-Time (RESCO)",
    "max_pressure": "Max-Pressure",
    "ippo": "IPPO (diff-wait, 1.0x)",
    "mappo": "MAPPO (diff-wait, 1.0x)",
    "ippo_mixed": "IPPO (diff-wait, Mixed)",
    "mappo_mixed": "MAPPO (diff-wait, Mixed)",
    "ippo_pressure": "IPPO (pressure, 1.0x)",
    "mappo_pressure": "MAPPO (pressure, 1.0x)",
    "ippo_pressure_mixed": "IPPO (pressure, Mixed)",
    "mappo_pressure_mixed": "MAPPO (pressure, Mixed)",
}


def main():
    parser = argparse.ArgumentParser(description="Heavy-traffic stress test on grid4x4.")
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--include-mixed", action="store_true")
    parser.add_argument("--include-pressure", action="store_true")
    parser.add_argument("--include-pressure-mixed", action="store_true")
    parser.add_argument("--reuse-cache", type=str, default=None, help="Optional JSON cache path to reuse matching (scale, controller, seeds) entries.")
    parser.add_argument("--out-prefix", type=str, default="stress_test_zeroshot")
    args = parser.parse_args()

    seeds = tuple(args.seeds)
    cache: dict[tuple[float, str], dict] = {}
    if args.reuse_cache:
        cache_path = Path(args.reuse_cache)
        if cache_path.exists():
            for item in json.loads(cache_path.read_text(encoding="utf-8")):
                if tuple(item.get("seeds", [])) == seeds and int(item.get("num_seconds", 0)) == args.num_seconds:
                    cache[(float(item["scale"]), str(item["controller"]))] = item

    controllers = ["fixedtime", "max_pressure", "ippo", "mappo"]
    if args.include_mixed:
        controllers.extend(["ippo_mixed", "mappo_mixed"])
    if args.include_pressure:
        controllers.extend(["ippo_pressure", "mappo_pressure"])
    if args.include_pressure_mixed:
        controllers.extend(["ippo_pressure_mixed", "mappo_pressure_mixed"])

    results = []
    for scale in args.scales:
        print(f"\n================ DEMAND SCALE: {scale:.1f}x ================")
        for ctrl in controllers:
            key = (float(scale), ctrl)
            if key in cache:
                print(f"[cached] {ctrl} @ {scale:.1f}x")
                results.append(cache[key])
                continue

            if ctrl == "fixedtime":
                res = evaluate_controller(
                    name=f"fixedtime_s{scale:g}",
                    action_fn=fixed_time_action,
                    seeds=seeds,
                    num_seconds=args.num_seconds,
                    fixed_ts=True,
                    scale=scale,
                    save_outputs=False,
                )
            elif ctrl == "max_pressure":
                mp = MaxPressureController()
                res = evaluate_controller(
                    name=f"max_pressure_s{scale:g}",
                    action_fn=mp.act,
                    seeds=seeds,
                    num_seconds=args.num_seconds,
                    fixed_ts=False,
                    reset_hook=mp.on_reset,
                    scale=scale,
                    save_outputs=False,
                )
            else:
                res = evaluate_checkpoint(
                    algo_name=f"{ctrl}_s{scale:g}",
                    ckpt_path=CHECKPOINT_DIR / f"{ctrl}_grid4x4.pt",
                    seeds=seeds,
                    num_seconds=args.num_seconds,
                    scale=scale,
                    save_outputs=False,
                )

            res["controller"] = ctrl
            results.append(res)

    json_path = OUTPUT_DIR / f"{args.out_prefix}.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    headers = [
        "Scale",
        "Controller",
        "Avg Wait (s)",
        "Avg Stopped",
        "Avg Speed (m/s)",
        "Avg Travel Time (s)",
        "Arrived / Departed",
    ]
    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---:", "---"] + ["---:" for _ in headers[2:]]) + " |",
    ]
    csv_rows = []

    for r in results:
        agg = r["aggregate"]
        sc = r["scale"]
        ctrl = r["controller"]
        md_lines.append(
            f"| {sc:.1f}x | {DISPLAY.get(ctrl, ctrl)} | "
            f"{agg['avg_waiting_time']['mean']:.2f} ± {agg['avg_waiting_time']['std']:.2f} | "
            f"{agg['avg_stopped']['mean']:.2f} ± {agg['avg_stopped']['std']:.2f} | "
            f"{agg['avg_speed']['mean']:.2f} ± {agg['avg_speed']['std']:.2f} | "
            f"{agg['mean_travel_time']['mean']:.2f} ± {agg['mean_travel_time']['std']:.2f} | "
            f"{agg['arrived_total']['mean']:.0f} / {agg['departed_total']['mean']:.0f} |"
        )
        csv_rows.append({
            "scale": sc,
            "controller": ctrl,
            "avg_waiting_time_mean": round(agg["avg_waiting_time"]["mean"], 4),
            "avg_waiting_time_std": round(agg["avg_waiting_time"]["std"], 4),
            "avg_stopped_mean": round(agg["avg_stopped"]["mean"], 4),
            "avg_stopped_std": round(agg["avg_stopped"]["std"], 4),
            "avg_speed_mean": round(agg["avg_speed"]["mean"], 4),
            "avg_speed_std": round(agg["avg_speed"]["std"], 4),
            "mean_travel_time_mean": round(agg["mean_travel_time"]["mean"], 4),
            "mean_travel_time_std": round(agg["mean_travel_time"]["std"], 4),
            "arrived_mean": round(agg["arrived_total"]["mean"], 2),
            "departed_mean": round(agg["departed_total"]["mean"], 2),
        })

    md_text = "\n".join(md_lines) + "\n"
    (OUTPUT_DIR / f"{args.out_prefix}.md").write_text(md_text, encoding="utf-8")
    with (OUTPUT_DIR / f"{args.out_prefix}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("\n================ STRESS TEST SUMMARY ================")
    print(md_text)
    print(f"Saved results -> {json_path}")


if __name__ == "__main__":
    main()
