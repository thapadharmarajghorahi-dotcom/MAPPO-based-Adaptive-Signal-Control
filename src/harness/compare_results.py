"""Aggregate all outputs/summary_*.json files into comparison tables."""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import OUTPUT_DIR  # noqa: E402

ORDER = ["fixedtime", "max_pressure", "ippo", "mappo", "ippo_pressure", "mappo_pressure"]

DISPLAY_NAMES = {
    "fixedtime": "Fixed-Time (RESCO)",
    "max_pressure": "Max-Pressure",
    "ippo": "IPPO (diff-wait)",
    "mappo": "MAPPO (diff-wait)",
    "ippo_pressure": "IPPO (pressure)",
    "mappo_pressure": "MAPPO (pressure)",
}


def load_summaries() -> list[dict]:
    files = list(OUTPUT_DIR.glob("summary_*.json"))
    by_name = {}
    for p in files:
        data = json.loads(p.read_text(encoding="utf-8"))
        by_name[data["controller"]] = data

    ordered_keys = [k for k in ORDER if k in by_name] + sorted(
        k for k in by_name if k not in ORDER
    )
    return [by_name[k] for k in ordered_keys]


def _fmt(entry: dict, key: str, decimals: int = 2) -> str:
    m = entry["aggregate"][key]["mean"]
    s = entry["aggregate"][key]["std"]
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def main():
    summaries = load_summaries()
    if not summaries:
        print("No summary_*.json files found in outputs/.")
        return

    headers = [
        "Controller",
        "Seeds",
        "Avg Waiting Time (s)",
        "Avg Stopped Vehicles",
        "Avg Speed (m/s)",
        "Avg Travel Time (s)",
        "Throughput (Arrived)",
        "Cumulative Mean Reward",
    ]

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:" for _ in headers[1:]]) + " |",
    ]
    csv_rows = []

    for s in summaries:
        ctrl = s["controller"]
        label = DISPLAY_NAMES.get(ctrl, ctrl)
        n_seeds = len(s["seeds"])
        agg = s["aggregate"]

        row_md = [
            label,
            str(n_seeds),
            _fmt(s, "avg_waiting_time", 2),
            _fmt(s, "avg_stopped", 2),
            _fmt(s, "avg_speed", 2),
            _fmt(s, "mean_travel_time", 2),
            _fmt(s, "arrived_total", 1),
            _fmt(s, "cumulative_mean_reward", 3),
        ]
        md_lines.append("| " + " | ".join(row_md) + " |")

        csv_rows.append({
            "controller": ctrl,
            "label": label,
            "n_seeds": n_seeds,
            "num_seconds": s["num_seconds"],
            "avg_waiting_time_mean": round(agg["avg_waiting_time"]["mean"], 4),
            "avg_waiting_time_std": round(agg["avg_waiting_time"]["std"], 4),
            "avg_stopped_mean": round(agg["avg_stopped"]["mean"], 4),
            "avg_stopped_std": round(agg["avg_stopped"]["std"], 4),
            "avg_speed_mean": round(agg["avg_speed"]["mean"], 4),
            "avg_speed_std": round(agg["avg_speed"]["std"], 4),
            "mean_travel_time_mean": round(agg["mean_travel_time"]["mean"], 4),
            "mean_travel_time_std": round(agg["mean_travel_time"]["std"], 4),
            "arrived_total_mean": round(agg["arrived_total"]["mean"], 2),
            "arrived_total_std": round(agg["arrived_total"]["std"], 2),
            "cumulative_mean_reward_mean": round(agg["cumulative_mean_reward"]["mean"], 4),
            "cumulative_mean_reward_std": round(agg["cumulative_mean_reward"]["std"], 4),
        })

    md_text = "\n".join(md_lines) + "\n"
    md_path = OUTPUT_DIR / "comparison_table.md"
    csv_path = OUTPUT_DIR / "comparison_table.csv"
    md_path.write_text(md_text, encoding="utf-8")

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(md_text)
    print(f"Wrote {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
