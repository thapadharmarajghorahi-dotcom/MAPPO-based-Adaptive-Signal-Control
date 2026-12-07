"""Generate publication-quality matplotlib figures for the progress report."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import OUTPUT_DIR  # noqa: E402

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe palette (Okabe-Ito inspired)
COLORS = {
    "fixedtime": "#7F8C8D",     # Slate Gray
    "max_pressure": "#E69F00",  # Amber/Orange
    "ippo": "#0072B2",          # Strong Blue
    "mappo": "#009E73",         # Teal Green
}

LABELS = {
    "fixedtime": "Fixed-Time (RESCO)",
    "max_pressure": "Max-Pressure",
    "ippo": "IPPO (Shared)",
    "mappo": "MAPPO (CTDE)",
}

SHORT_LABELS = {
    "fixedtime": "Fixed-Time\n(RESCO)",
    "max_pressure": "Max-Pressure",
    "ippo": "IPPO\n(Shared)",
    "mappo": "MAPPO\n(CTDE)",
}

ORDER = ["fixedtime", "max_pressure", "ippo", "mappo"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def _read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_summaries() -> dict[str, dict]:
    summaries = {}
    for k in ORDER:
        p = OUTPUT_DIR / f"summary_{k}.json"
        summaries[k] = json.loads(p.read_text(encoding="utf-8"))
    return summaries


def plot_training_curves(summaries: dict[str, dict]):
    ippo_rows = _read_csv(OUTPUT_DIR / "train_ippo_grid4x4.csv")
    mappo_rows = _read_csv(OUTPUT_DIR / "train_mappo_grid4x4.csv")

    eps = [int(r["episode"]) for r in ippo_rows]
    ippo_wait = [float(r["avg_waiting_time"]) for r in ippo_rows]
    mappo_wait = [float(r["avg_waiting_time"]) for r in mappo_rows]
    ippo_stop = [float(r["avg_stopped"]) for r in ippo_rows]
    mappo_stop = [float(r["avg_stopped"]) for r in mappo_rows]

    ft_wait = summaries["fixedtime"]["aggregate"]["avg_waiting_time"]["mean"]
    mp_wait = summaries["max_pressure"]["aggregate"]["avg_waiting_time"]["mean"]
    ft_stop = summaries["fixedtime"]["aggregate"]["avg_stopped"]["mean"]
    mp_stop = summaries["max_pressure"]["aggregate"]["avg_stopped"]["mean"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)

    # Panel (a): Waiting Time
    ax = axes[0]
    ax.plot(eps, ippo_wait, color=COLORS["ippo"], marker="o", markersize=4.2, linewidth=2.0, label="IPPO (Training)")
    ax.plot(eps, mappo_wait, color=COLORS["mappo"], marker="s", markersize=4.2, linewidth=2.0, label="MAPPO CTDE (Training)")
    ax.axhline(ft_wait, color=COLORS["fixedtime"], linestyle="--", linewidth=1.6, label=f"Fixed-Time ({ft_wait:.2f} s)")
    ax.axhline(mp_wait, color=COLORS["max_pressure"], linestyle=":", linewidth=1.9, label=f"Max-Pressure ({mp_wait:.2f} s)")
    ax.set_title("(a) Episode Mean Waiting Time")
    ax.set_xlabel("Training Episode (3600 s each)")
    ax.set_ylabel("Mean Waiting Time (s)")
    ax.set_xlim(1, max(eps))
    ax.set_ylim(0, max(max(ippo_wait), max(mappo_wait)) * 1.12)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    # Panel (b): Stopped Vehicles
    ax = axes[1]
    ax.plot(eps, ippo_stop, color=COLORS["ippo"], marker="o", markersize=4.2, linewidth=2.0, label="IPPO (Training)")
    ax.plot(eps, mappo_stop, color=COLORS["mappo"], marker="s", markersize=4.2, linewidth=2.0, label="MAPPO CTDE (Training)")
    ax.axhline(ft_stop, color=COLORS["fixedtime"], linestyle="--", linewidth=1.6, label=f"Fixed-Time ({ft_stop:.2f})")
    ax.axhline(mp_stop, color=COLORS["max_pressure"], linestyle=":", linewidth=1.9, label=f"Max-Pressure ({mp_stop:.2f})")
    ax.set_title("(b) Episode Mean Stopped Vehicles")
    ax.set_xlabel("Training Episode (3600 s each)")
    ax.set_ylabel("Mean Stopped Vehicles (Queue Proxy)")
    ax.set_xlim(1, max(eps))
    ax.set_ylim(0, max(max(ippo_stop), max(mappo_stop)) * 1.12)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    fig.tight_layout(pad=1.6)
    out = FIG_DIR / "fig_training_curves.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_benchmark_comparison(summaries: dict[str, dict]):
    metrics = [
        ("avg_waiting_time", "(a) Average Waiting Time (s)", "Seconds (lower is better)", "{:.2f}"),
        ("avg_stopped", "(b) Average Stopped Vehicles", "Vehicles (lower is better)", "{:.2f}"),
        ("mean_travel_time", "(c) Average Travel Time (s)", "Seconds (lower is better)", "{:.1f}"),
        ("avg_speed", "(d) Average Network Speed (m/s)", "m/s (higher is better)", "{:.2f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.6), dpi=300)
    x = np.arange(len(ORDER))
    colors = [COLORS[k] for k in ORDER]
    xlabels = [SHORT_LABELS[k] for k in ORDER]

    for ax, (key, title, ylabel, fmt) in zip(axes.flat, metrics):
        means = [summaries[k]["aggregate"][key]["mean"] for k in ORDER]
        stds = [summaries[k]["aggregate"][key]["std"] for k in ORDER]

        bars = ax.bar(
            x,
            means,
            yerr=stds,
            capsize=4.5,
            width=0.58,
            color=colors,
            edgecolor="#222222",
            linewidth=0.8,
            error_kw={"elinewidth": 1.3, "ecolor": "#222222"},
            zorder=3,
        )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.grid(axis="x", visible=False)

        top = max(m + s for m, s in zip(means, stds))
        if key == "mean_travel_time":
            ax.set_ylim(100, top * 1.12)
        elif key == "avg_speed":
            ax.set_ylim(0, top * 1.18)
        else:
            ax.set_ylim(0, top * 1.18)

        y_min, y_max = ax.get_ylim()
        offset = (y_max - y_min) * 0.03
        for bar, m, s in zip(bars, means, stds):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                m + s + offset,
                fmt.format(m),
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#1A1A1A",
            )

    fig.tight_layout(pad=1.8)
    out = FIG_DIR / "fig_benchmark_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _load_seed_series(controller: str, seeds=(42, 43, 44, 45, 46)) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    waits, stops = [], []
    times = None
    for s in seeds:
        path = OUTPUT_DIR / f"{controller}_grid4x4_seed{s}.csv"
        if controller == "fixedtime" and s == 42:
            alt = OUTPUT_DIR / "fixedtime_grid4x4_seed42_3600s.csv"
            if alt.exists():
                path = alt
        rows = _read_csv(path)
        t = np.array([float(r["sim_time_s"]) for r in rows])
        w = np.array([float(r["system_mean_waiting_time"]) for r in rows])
        st = np.array([float(r["system_total_stopped"]) for r in rows])
        if times is None:
            times = t
        waits.append(w)
        stops.append(st)
    return times, np.stack(waits, axis=0), np.stack(stops, axis=0)


def _moving_avg(arr: np.ndarray, window: int = 6) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


def plot_timeseries():
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.8), dpi=300, sharex=True)

    for ctrl in ORDER:
        times, waits, stops = _load_seed_series(ctrl)
        w_mean = _moving_avg(waits.mean(axis=0), window=6)
        w_std = _moving_avg(waits.std(axis=0), window=6)
        s_mean = _moving_avg(stops.mean(axis=0), window=6)
        s_std = _moving_avg(stops.std(axis=0), window=6)

        lw = 2.2 if ctrl == "mappo" else 1.8
        ls = "--" if ctrl == "fixedtime" else "-"

        axes[0].plot(times, w_mean, color=COLORS[ctrl], linewidth=lw, linestyle=ls, label=LABELS[ctrl])
        axes[0].fill_between(times, np.maximum(0, w_mean - w_std), w_mean + w_std, color=COLORS[ctrl], alpha=0.12)

        axes[1].plot(times, s_mean, color=COLORS[ctrl], linewidth=lw, linestyle=ls, label=LABELS[ctrl])
        axes[1].fill_between(times, np.maximum(0, s_mean - s_std), s_mean + s_std, color=COLORS[ctrl], alpha=0.12)

    for ax in axes:
        ax.axvspan(1200, 2400, color="#F4D03F", alpha=0.18, zorder=0, label="Peak Rush-Hour Window (1200–2400 s)")
        ax.set_xlim(0, 3600)

    axes[0].set_title("(a) Network Mean Waiting Time Across 3600 s Episode (5-Seed Mean, 30 s Moving Avg)")
    axes[0].set_ylabel("Mean Waiting Time (s)")
    axes[0].set_ylim(bottom=0)

    axes[1].set_title("(b) Network Stopped Vehicles Across 3600 s Episode (5-Seed Mean, 30 s Moving Avg)")
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Stopped Vehicles")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xticks(np.arange(0, 3601, 600))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=9.5,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93], pad=1.5)
    out = FIG_DIR / "fig_timeseries_rushhour.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_architecture():
    """Draw a clean, balanced CTDE MAPPO system architecture diagram."""
    fig, ax = plt.subplots(figsize=(11.0, 7.2), dpi=300)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, fc, ec, title_color="#111111"):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=3,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8.8, color="#333333", zorder=4)

    def arrow(x1, y1, x2, y2, ls="-", color="#2C3E50", rad=0.0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.65,head_width=0.38",
                lw=1.6, ls=ls, color=color,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=5,
        )

    # Shaded Training-Only zone (CTDE)
    train_zone = FancyBboxPatch(
        (0.55, 0.25), 9.9, 2.95,
        boxstyle="round,pad=0.08,rounding_size=0.18",
        facecolor="#F8F9FA", edgecolor="#95A5A6", linewidth=1.2, linestyle="--", zorder=1,
    )
    ax.add_patch(train_zone)
    ax.text(5.50, 3.04, "Centralized Training Only (Discarded at Execution)",
            ha="center", va="center", fontsize=8.5, style="italic", color="#5D6D7E",
            bbox=dict(facecolor="#F8F9FA", edgecolor="none", pad=2.0), zorder=4)

    # Top: SUMO Environment
    draw_box(
        1.2, 5.75, 8.6, 1.10,
        "SUMO Traffic Simulation Environment (RESCO grid4x4)",
        "16 Signalized Intersections (A0..D3)  |  libsumo (Headless Training) / TraCI (GUI Demo)",
        fc="#EBF5FB", ec="#2874A6", title_color="#1B4F72",
    )

    # Middle-Left: Shared Decentralized Actor
    draw_box(
        1.2, 3.75, 4.1, 1.15,
        "Shared Decentralized Actor",
        r"$\pi_\theta(a_i^t \mid \tilde{o}_i^t, \mathrm{id}_i)$  +  RunningMeanStd" + "\n(Retained for Execution)",
        fc="#E8F8F5", ec="#117A65", title_color="#0E6251",
    )

    # Middle-Right: Reward & Centralized Critic
    draw_box(
        5.7, 3.75, 4.1, 1.15,
        "Reward & Centralized CTDE Critic",
        r"$r_i^t$: diff-waiting-time   |   $V_\phi(s_i^{\mathrm{nbr/global}})$" + "\n(Used During Training Only)",
        fc="#FEF9E7", ec="#B7950B", title_color="#7D6608",
    )

    # Lower-Middle: On-Policy Rollout Buffer
    draw_box(
        1.6, 1.85, 7.8, 0.95,
        "On-Policy Rollout Buffer (Cleared After Every Update)",
        r"Stores $T \times N$ transitions: $(o_i^t,\; s_i^t,\; a_i^t,\; \log\pi_\theta,\; r_i^t,\; V_\phi,\; d_i^t)$  ($T = 180,\; N = 16$)",
        fc="#FFFFFF", ec="#5D6D7E", title_color="#2C3E50",
    )

    # Bottom: MAPPO Trainer
    draw_box(
        1.6, 0.45, 7.8, 0.95,
        "MAPPO Trainer (On-Policy Update)",
        r"GAE ($\gamma=0.99,\;\lambda=0.95$)  +  Clipped PPO Surrogate Loss ($\epsilon=0.2$, 4 Epochs, 4 Minibatches)",
        fc="#F4ECF7", ec="#7D3C98", title_color="#512E5F",
    )

    # Environment <-> Actor
    arrow(2.55, 5.75, 2.55, 4.92, color="#1B4F72")
    ax.text(2.40, 5.33, r"Local obs $o_i^t$", ha="right", va="center", fontsize=8.6, color="#1B4F72")

    arrow(3.95, 4.92, 3.95, 5.75, color="#117A65")
    ax.text(4.10, 5.33, r"Action $a_i^t$", ha="left", va="center", fontsize=8.6, color="#117A65")

    # Environment -> Critic/Reward
    arrow(7.75, 5.75, 7.75, 4.92, color="#7D6608")
    ax.text(7.90, 5.33, r"Neighbor/global $s_i^t$, reward $r_i^t$", ha="left", va="center", fontsize=8.6, color="#7D6608")

    # Actor & Critic -> Buffer
    arrow(3.25, 3.75, 3.25, 2.82, color="#2C3E50")
    ax.text(3.40, 3.50, r"$o_i^t, a_i^t, \log\pi$", ha="left", va="center", fontsize=8.3, color="#2C3E50")

    arrow(7.75, 3.75, 7.75, 2.82, color="#2C3E50")
    ax.text(7.90, 3.50, r"$s_i^t, r_i^t, V_\phi$", ha="left", va="center", fontsize=8.3, color="#2C3E50")

    # Buffer -> Trainer
    arrow(5.50, 1.85, 5.50, 1.42, color="#512E5F")

    # Trainer -> Actor (parameter update, left routing)
    ax.plot([1.6, 0.30, 0.30], [0.92, 0.92, 4.32], ls="--", lw=1.6, color="#117A65", zorder=4)
    arrow(0.30, 4.32, 1.18, 4.32, ls="--", color="#117A65")
    ax.text(0.18, 2.65, r"Actor $\theta$ update", rotation=90, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#117A65")

    # Trainer -> Critic (parameter update, right routing)
    ax.plot([9.4, 10.70, 10.70], [0.92, 0.92, 4.32], ls="--", lw=1.6, color="#B7950B", zorder=4)
    arrow(10.70, 4.32, 9.82, 4.32, ls="--", color="#B7950B")
    ax.text(10.84, 2.65, r"Critic $\phi$ update", rotation=270, ha="center", va="center",
            fontsize=8.6, fontweight="bold", color="#B7950B")

    out = FIG_DIR / "fig_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_gantt():
    """Draw an 8-month project Gantt chart showing completed vs. remaining work."""
    tasks = [
        ("Literature Review & Env Setup (libsumo)", 0.0, 1.0, "done"),
        ("Fixed-Time & Max-Pressure Baselines", 1.0, 1.0, "done"),
        ("Independent PPO (IPPO) Baseline", 2.0, 1.0, "done"),
        ("Multi-Agent MAPPO (CTDE) & 5-Seed Eval", 3.0, 2.0, "done"),
        ("Critic & Reward Ablation Studies", 5.0, 1.2, "todo"),
        ("Heavy-Traffic & Demand Generalization Tests", 5.8, 1.2, "todo"),
        ("Deployment Packaging & Final Thesis", 7.0, 1.0, "todo"),
    ]

    fig, ax = plt.subplots(figsize=(10.6, 4.6), dpi=300)
    y_pos = np.arange(len(tasks))[::-1]

    for y, (name, start, dur, status) in zip(y_pos, tasks):
        color = "#009E73" if status == "done" else "#E69F00"
        hatch = None if status == "done" else "///"
        alpha = 0.90 if status == "done" else 0.78
        ax.barh(
            y, dur, left=start, height=0.56,
            color=color, edgecolor="#222222", linewidth=0.9,
            hatch=hatch, alpha=alpha, zorder=3,
        )
        tag = "Done" if status == "done" else "Planned"
        ax.text(
            start + dur / 2.0, y, tag,
            ha="center", va="center", fontsize=8.5, fontweight="bold",
            color="white" if status == "done" else "#1A1A1A", zorder=4,
        )

    # Current progress marker
    ax.axvline(5.0, color="#C0392B", linestyle="--", linewidth=1.8, zorder=5)
    ax.text(5.12, len(tasks) - 1.0, "Current Progress (End of Month 5)", color="#C0392B",
            fontsize=9.2, fontweight="bold", va="center", ha="left",
            bbox=dict(facecolor="white", edgecolor="#C0392B", boxstyle="round,pad=0.25", alpha=0.92))

    ax.set_yticks(y_pos)
    ax.set_yticklabels([t[0] for t in tasks], fontsize=9.6)
    ax.set_xlim(0, 8)
    ax.set_xticks(np.arange(0, 9, 1))
    ax.set_xticklabels([f"M{m}" for m in range(0, 9)])
    ax.set_xlabel("Project Timeline (Months)")
    ax.set_title("8-Month Project Schedule and Current Progress", pad=12)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    legend_handles = [
        Patch(facecolor="#009E73", edgecolor="#222222", label="Completed Milestone"),
        Patch(facecolor="#E69F00", edgecolor="#222222", hatch="///", alpha=0.78, label="Remaining Work"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout(pad=1.4)
    out = FIG_DIR / "fig_gantt.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    summaries = _load_summaries()
    plot_training_curves(summaries)
    plot_benchmark_comparison(summaries)
    plot_timeseries()
    plot_architecture()
    plot_gantt()


if __name__ == "__main__":
    main()
