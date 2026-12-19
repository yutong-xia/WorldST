"""Records of the traffic subsets: one npz + json per replay, one day.json per day, one index CSV. Never overwrites.

out/day_<seed>/day.json
out/day_<seed>/replays/<replay_id>.npz|.json
out/index.csv
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..common import atomic_write as _atomic_write
from ..common import atomic_write_pair, save_npz
from ..common import to_json as _json

ARRAY_KEYS = ("frame_t", "lane_count", "lane_wait", "phase_plan_1s", "phase_written_1s", "phase_applied_1s", "action_command",
              "hash_steps", "hash_values", "dep_id", "dep_entry", "dep_route")
INDEX_COLUMNS = ("day_seed", "replay_id", "kind", "root_id", "candidate_type", "rank_set_id", "m", "d", "dose",
                 "hamming_to_fixed", "divergence_decision", "probe_role", "wall_seconds", "npz")


def departure_digest(dep_id: np.ndarray, dep_entry: np.ndarray, dep_route: np.ndarray) -> str:
    h = hashlib.sha256()
    for i, e, r in zip(dep_id.tolist(), dep_entry.tolist(), dep_route.tolist()):
        h.update(f"{i}|{e}|{r}\n".encode())
    return h.hexdigest()


def day_dir(out: Path, day_seed: int) -> Path:
    return Path(out) / f"day_{int(day_seed)}"


def replay_paths(ddir: Path, replay_id: str) -> tuple[Path, Path]:
    base = Path(ddir) / "replays" / replay_id
    return base.with_suffix(".npz"), base.with_suffix(".json")


def replay_done(ddir: Path, replay_id: str) -> bool:
    npz, js = replay_paths(ddir, replay_id)
    return npz.is_file() and js.is_file()


def write_replay(ddir: Path, result: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Write arrays and sidecar; refuse to overwrite. Adds departure digest, cost totals and the plan-fidelity flag."""
    npz, js = replay_paths(ddir, result["replay_id"])
    if js.exists():
        raise FileExistsError(f"{js} exists; a run is never overwritten")
    arrays = {k: result[k] for k in ARRAY_KEYS}
    arrays.update({f"cost_{k}": v for k, v in result["cost"].items()})
    meta = {**meta, "replay_id": result["replay_id"], "run": result["run"],
            "state_hash_version": result.get("state_hash_version", "state_hash_v1"),
            "departure_digest": departure_digest(result["dep_id"], result["dep_entry"], result["dep_route"]),
            "n_departures": int(result["dep_id"].shape[0]),
            "plan_equals_applied": bool(np.array_equal(result["phase_plan_1s"], result["phase_applied_1s"])),
            "n_frames": int(result["frame_t"].shape[0]),
            "cost_totals": {k: float(v.sum(dtype=np.float64)) for k, v in result["cost"].items() if k == "delay_proxy_vs"}}
    # the pair is written together; a crash leaves no sidecar, so the replay counts as not done (replay_done)
    atomic_write_pair([(npz, lambda p: save_npz(p, arrays)),
                       (js, lambda p: Path(p).write_text(json.dumps(meta, indent=1, default=_json,
                                                                    allow_nan=False) + "\n"))])
    return meta


def read_replay(ddir: Path, replay_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz, js = replay_paths(ddir, replay_id)
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(js.read_text())


def write_day(ddir: Path, doc: dict[str, Any], name: str = "day.json") -> None:
    path = Path(ddir) / name
    if path.exists() and name == "day.json":
        raise FileExistsError(f"{path} exists; a run is never overwritten")
    _atomic_write(path, lambda p: Path(p).write_text(json.dumps(doc, indent=1, default=_json, allow_nan=False) + "\n"))


def read_day(ddir: Path) -> dict[str, Any]:
    return json.loads((Path(ddir) / "day.json").read_text())


def write_index(out: Path) -> Path:
    """Rewrite out/index.csv from all replay sidecars (safe to regenerate)."""
    rows = []
    for js in sorted(Path(out).glob("day_*/replays/*.json")):
        m = json.loads(js.read_text())
        am = m.get("action_meta") or {}
        rows.append({"day_seed": m["day_seed"], "replay_id": m["replay_id"], "kind": m["kind"],
                     "root_id": m.get("root_id"), "candidate_type": am.get("candidate_type"),
                     "rank_set_id": am.get("rank_set_id"), "m": am.get("m"), "d": am.get("d"),
                     "dose": am.get("dose"), "hamming_to_fixed": am.get("hamming_to_fixed"),
                     "divergence_decision": am.get("divergence_decision"), "probe_role": json.dumps(m.get("probe_role")),
                     "wall_seconds": m["run"]["wall_seconds"], "npz": js.with_suffix(".npz").as_posix()})
    path = Path(out) / "index.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        w.writeheader(); w.writerows(rows)
    return path
