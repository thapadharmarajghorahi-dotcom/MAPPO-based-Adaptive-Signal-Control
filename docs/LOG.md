# Work Log

## 2026-11-01 (Day 1) — Environment setup

### Environment
- Python 3.10.x (venv at .venv; system default is 3.13.4)
- SUMO 1.27.1
- sumo-rl pinned: <paste hash from requirements-local.txt>
- gymnasium pinned (1.x incompatible with Python 3.10 — TypeError in typing generics)

### Done
- Project scaffold (src, configs, outputs, checkpoints, third_party, docs, notebooks)
- Venv built with Python 3.10 (not 3.13)
- SUMO-RL cloned to third_party/sumo-rl, installed editable
- PyTorch CPU + gymnasium + pettingzoo + analysis libs installed in venv
- Full import test passed: torch, sumo_rl, gymnasium, pettingzoo, traci
- requirements-local.txt frozen with versions + pinned commits
- First commit
- Random-action smoke test passed: 16 agents, obs (33,), action Discrete(8), 60 steps/episode
- Interface contract captured in docs/interfaces.md
- Artifacts: src/run_random_baseline.py, outputs/day1_random_baseline.csv, outputs/day1_sumo_gui.png
### Issues encountered & resolved
- `.venv` created against wrong Python (3.13) in an earlier attempt → recreated with py -3.10
- gymnasium 1.x crashed on import (typing generics on Py3.10) → pinned to 0.2x

### Next (Day 2)
- src/run_random_baseline.py — random-action SUMO-RL smoke test on 4x4 RESCO grid
- Save CSV + GUI screenshot to outputs/
- Confirm PettingZoo agent count and observation shape

## Day 2 — Fixed-time baseline

### Grid decision
- SUMO-RL's bundled RESCO nets contain only `grid4x4` (no `grid3x3`).
- 4x4 (16 agents) used as primary grid.
- 3x3 scalability experiment → future work.

### Metric keys (confirmed via src/probe_infos.py)
| Key | Meaning |
|---|---|
| system_mean_waiting_time | Primary: average waiting time |
| system_total_stopped | Primary: queue proxy (stopped vehicles) |
| system_mean_speed | Secondary: flow smoothness |
| system_total_arrived | Throughput |
| system_total_departed | Demand loaded |

Per-agent keys also available: `<id>_stopped`, `<id>_accumulated_waiting_time`, `<id>_average_speed`.

### Baseline results (4x4, 300s, seeds 42/43/44)
| Seed | avg_wait (s) | avg_stopped | avg_speed (m/s) |
|---|---|---|---|
| 42 | 9.06 | 8.27 | 8.67 |
| 43 | <fill> | <fill> | <fill> |
| 44 | <fill> | <fill> | <fill> |

### Artifacts
- `src/probe_infos.py` — one-off info-key probe
- `src/env/fixed_time.py` — Baseline 1 implementation
- `outputs/fixedtime_grid4x4_seed{42,43,44}.csv`

### Layout fix
- Added `paths.py` at project root; scripts do `sys.path.insert(0, project_root); from paths import ...`.
- Avoids `parents[N]` fragility when moving scripts between `src/` subfolders.

### Next (Day 3)
- `src/algorithms/ppo.py` scaffold against a mock env
- Wire PPO to the real env, log same metric keys as baseline
- First fixed-time vs PPO comparison on the same 3 seeds

## 2026-12-05 — Full 3600s RESCO Benchmark Ladder (libsumo + Fixed-Time + Max-Pressure + IPPO + MAPPO)

### Environment & Harness Upgrades
- Installed `libsumo==1.29.0` (`LIBSUMO_AS_TRACI=1` via `importlib.util.find_spec` before `sumo_rl` import in `src/env/make_env.py`), reducing 3600 s episode runtime from ~160 s (TraCI socket) to ~8–11 s.
- Added shared 5-seed (`42..46`), 3600 s evaluation harness (`src/harness/eval_runner.py`) with SUMO `--tripinfo-output` parsing for exact `mean_travel_time` and `src/harness/compare_results.py` for Markdown/CSV aggregation.

### Implemented Controllers
- `src/env/fixed_time.py` — RESCO native fixed schedule (`fixed_ts=True`)
- `src/algorithms/max_pressure.py` — Varaiya Max-Pressure analytical baseline
- `src/algorithms/common.py` & `src/algorithms/trainer.py` — `RunningMeanStd` obs normalization, `ActorNet` / `CriticNet` (LayerNorm + orthogonal init), strictly on-policy `RolloutBuffer` + GAE + clipped PPO update
- `src/algorithms/ippo.py` — Parameter-shared IPPO (local critic, 25 episodes of 3600 s)
- `src/algorithms/mappo.py` — Parameter-shared CTDE MAPPO (neighbor-augmented centralized critic, 25 episodes of 3600 s)

### Benchmark Results (`grid4x4`, 3600 s, seeds 42–46, Mean ± Std)
| Controller | Avg Wait (s) | Avg Stopped | Avg Speed (m/s) | Avg Travel Time (s) | Throughput (Arrived) | Cum. Mean Reward |
|---|---:|---:|---:|---:|---:|---:|
| Fixed-Time (RESCO) | 6.41 ± 0.03 | 26.82 ± 0.05 | 7.58 ± 0.01 | 202.89 ± 0.17 | 1440.0 ± 0.7 | -0.146 ± 0.003 |
| Max-Pressure | 0.55 ± 0.01 | 7.07 ± 0.06 | 10.19 ± 0.02 | 152.91 ± 0.34 | 1457.8 ± 2.6 | -0.012 ± 0.005 |
| IPPO (Shared) | 0.45 ± 0.01 | 5.56 ± 0.04 | 10.74 ± 0.04 | 145.96 ± 0.37 | 1459.0 ± 2.1 | -0.006 ± 0.006 |
| MAPPO (CTDE) | 0.40 ± 0.02 | 5.09 ± 0.10 | 10.78 ± 0.04 | 144.57 ± 0.47 | 1459.0 ± 2.4 | -0.004 ± 0.002 |