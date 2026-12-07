"""Unified SUMO-RL environment factory and utilities for RESCO grid4x4."""

import importlib.util
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paths import RESCO_NETS  # noqa: E402


def enable_libsumo(use_gui: bool = False) -> bool:
    """Enable in-process libsumo before importing sumo_rl/traci when headless.

    Uses importlib.util.find_spec so libsumo/traci are NOT imported before
    LIBSUMO_AS_TRACI=1 is set in the environment.
    """
    if use_gui:
        os.environ.pop("LIBSUMO_AS_TRACI", None)
        return False
    if importlib.util.find_spec("libsumo") is None:
        return False
    os.environ["LIBSUMO_AS_TRACI"] = "1"
    return True


def make_grid4x4_env(
    seed: int = 42,
    num_seconds: int = 3600,
    delta_time: int = 5,
    yellow_time: int = 2,
    min_green: int = 5,
    reward_fn: str = "diff-waiting-time",
    fixed_ts: bool = False,
    use_gui: bool = False,
    tripinfo_relpath: str | None = None,
    sumo_warnings: bool = False,
    scale: float = 1.0,
):
    """Create a PettingZoo ParallelEnv on RESCO grid4x4."""
    enable_libsumo(use_gui=use_gui)
    import sumo_rl

    net_dir = RESCO_NETS / "grid4x4"
    net_file = net_dir / "grid4x4.net.xml"
    route_file = net_dir / "grid4x4_1.rou.xml"

    cmd_parts: list[str] = []
    if scale != 1.0:
        cmd_parts.extend(["--scale", str(scale)])
    if tripinfo_relpath is not None:
        trip_path = Path(tripinfo_relpath)
        trip_path.parent.mkdir(parents=True, exist_ok=True)
        # env.py uses additional_sumo_cmd.split(), so keep path relative without spaces
        cmd_parts.extend(["--tripinfo-output", tripinfo_relpath])
    additional_cmd = " ".join(cmd_parts) if cmd_parts else None

    return sumo_rl.parallel_env(
        net_file=str(net_file),
        route_file=str(route_file),
        use_gui=use_gui,
        num_seconds=num_seconds,
        delta_time=delta_time,
        yellow_time=yellow_time,
        min_green=min_green,
        reward_fn=reward_fn,
        fixed_ts=fixed_ts,
        sumo_seed=seed,
        sumo_warnings=sumo_warnings,
        additional_sumo_cmd=additional_cmd,
    )


def get_sumo_env(pz_env):
    """Unwrap a PettingZoo ParallelEnv to the underlying SumoEnvironment."""
    cur = pz_env
    visited = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if hasattr(cur, "traffic_signals"):
            return cur
        if hasattr(cur, "aec_env"):
            cur = cur.aec_env
        elif hasattr(cur, "env"):
            cur = cur.env
        elif hasattr(cur, "unwrapped") and cur.unwrapped is not cur:
            cur = cur.unwrapped
        else:
            break
    raise AttributeError("Could not locate underlying SumoEnvironment with .traffic_signals")


def parse_tripinfo(xml_path: Path) -> dict:
    """Parse SUMO --tripinfo-output XML for completed trip metrics."""
    if not xml_path.exists():
        return {
            "completed_trips": 0,
            "mean_travel_time": float("nan"),
            "tripinfo_mean_waiting_time": float("nan"),
        }
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return {
            "completed_trips": 0,
            "mean_travel_time": float("nan"),
            "tripinfo_mean_waiting_time": float("nan"),
        }

    trips = root.findall("tripinfo")
    if not trips:
        return {
            "completed_trips": 0,
            "mean_travel_time": float("nan"),
            "tripinfo_mean_waiting_time": float("nan"),
        }

    durations = [float(t.attrib["duration"]) for t in trips]
    waits = [float(t.attrib["waitingTime"]) for t in trips]
    return {
        "completed_trips": len(trips),
        "mean_travel_time": sum(durations) / len(durations),
        "tripinfo_mean_waiting_time": sum(waits) / len(waits),
    }


def get_grid4x4_neighbors(agent_ids: list[str]) -> dict[str, list[str | None]]:
    """Map each grid4x4 intersection ID (A0..D3) to [N, S, E, W] neighbors."""
    agent_set = set(agent_ids)
    neighbors: dict[str, list[str | None]] = {}
    for aid in agent_ids:
        col, row = aid[0], int(aid[1:])
        candidates = [
            f"{col}{row + 1}",               # North
            f"{col}{row - 1}",               # South
            f"{chr(ord(col) + 1)}{row}",     # East
            f"{chr(ord(col) - 1)}{row}",     # West
        ]
        neighbors[aid] = [c if c in agent_set else None for c in candidates]
    return neighbors
