# Environment Interface Contract (updated Day 2)

Verified: `python src/probe_infos.py` on grid4x4, seed 42, 2026-12-05.

## Grid
- `grid4x4` from RESCO (only regular grid in bundled SUMO-RL nets)
- net:   third_party/sumo-rl/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml
- route: third_party/sumo-rl/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml

## Agents
- Count: 16 (one per TLS)
- IDs: A0..A3, B0..B3, C0..C3, D0..D3
- API: PettingZoo ParallelEnv

## Observation
- Shape: (33,) per agent
- Type: numpy.ndarray

## Action
- Space: gymnasium.spaces.Discrete(8)  # 8 valid signal phases

## Step
- delta_time = 5 s per decision
- num_seconds = 3600 default (720 steps per episode; full RESCO horizon)
- Reward fn used: "diff-waiting-time"
- Headless execution uses `libsumo` (`LIBSUMO_AS_TRACI=1` set before importing `sumo_rl`/`traci`) via `src/env/make_env.py`

## Info dict keys (system-wide, identical for all agents in same step)
- system_mean_waiting_time : float
- system_total_stopped      : int
- system_mean_speed         : float
- system_total_arrived      : int
- system_total_departed     : int

## Tripinfo XML metrics (via `--tripinfo-output` parsed on `env.close()`)
- mean_travel_time          : float (mean `<tripinfo duration=...>` across completed trips)
- completed_trips           : int
- tripinfo_mean_waiting_time: float

## Per-agent info keys
- <agent_id>_stopped
- <agent_id>_accumulated_waiting_time
- <agent_id>_average_speed

## Downstream implications
- Parameter-shared ActorNet input dim: 33 + 16 (obs + agent one-hot) = 49, output dim: 8 (Categorical over 8 logits)
- IPPO CriticNet input dim: 33 + 16 = 49 (local obs + agent one-hot)
- MAPPO CTDE CriticNet input dim:
  - `neighbor` (default): 5 * 33 + 16 = 181 (`[obs_i, obs_N, obs_S, obs_E, obs_W, agent_one_hot]`, zero-padded at grid edges)
  - `global`: 16 * 33 + 16 = 544 (`[obs_all_16, agent_one_hot]`)
- All algorithms log through `src/harness/eval_runner.py` across seeds 42..46 to keep comparison apples-to-apples