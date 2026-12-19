"""Records of the power and water subsets: one npz + json per replay, one day.json per day, one index CSV. Never
overwrites. Same layout as the traffic records (OUT/day_<seed>/day.json, OUT/day_<seed>/replays/<replay_id>.npz|.json,
OUT/index.csv); the array keys are the domain's (`power.ARRAY_KEYS`, `water.ARRAY_KEYS`)."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..common import atomic_write as _atomic_write
from ..common import atomic_write_pair, save_npz
from ..common import to_json, write_json  # noqa: F401  (re-exported for the generator)

INDEX_COLUMNS = ("day_seed", "replay_id", "kind", "root_id", "candidate_id", "candidate_type", "rank_set_id",
                 "sched_set_id", "m", "d", "budget", "outcome_class", "outcome_reason", "wall_seconds", "npz")


def day_dir(out: Path, day_seed: int) -> Path:
    return Path(out) / f"day_{int(day_seed)}"


def replay_paths(ddir: Path, replay_id: str) -> tuple[Path, Path]:
    base = Path(ddir) / "replays" / replay_id
    return base.with_suffix(".npz"), base.with_suffix(".json")


def replay_done(ddir: Path, replay_id: str) -> bool:
    npz, js = replay_paths(ddir, replay_id)
    return npz.is_file() and js.is_file()


def write_replay(ddir: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    if "replay_id" not in meta:
        raise KeyError("meta needs replay_id")
    npz, js = replay_paths(ddir, meta["replay_id"])
    if js.exists():
        raise FileExistsError(f"{js} exists; a run is never overwritten")
    # the pair is written together; a crash leaves no sidecar, so the replay counts as not done (replay_done)
    atomic_write_pair([(npz, lambda p: save_npz(p, arrays)),
                       (js, lambda p: Path(p).write_text(json.dumps(meta, indent=1, default=to_json,
                                                                    allow_nan=False) + "\n"))])


def read_replay(ddir: Path, replay_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    npz, js = replay_paths(ddir, replay_id)
    with np.load(npz, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(js.read_text())


def write_index(out: Path) -> Path:
    """Rewrite OUT/index.csv from every replay sidecar (safe to regenerate)."""
    rows = []
    for js in sorted(Path(out).glob("day_*/replays/*.json")):
        m = json.loads(js.read_text())
        am = m.get("action_meta") or {}
        oc = m.get("outcome") or {}
        rows.append({"day_seed": m["day_seed"], "replay_id": m["replay_id"], "kind": m["kind"],
                     "root_id": m.get("root_id"), "candidate_id": m.get("candidate_id"),
                     "candidate_type": am.get("candidate_type"), "rank_set_id": am.get("rank_set_id"),
                     "sched_set_id": am.get("sched_set_id"), "m": am.get("m"), "d": am.get("d"),
                     "budget": am.get("budget"), "outcome_class": oc.get("class"), "outcome_reason": oc.get("reason"),
                     "wall_seconds": (m.get("run") or {}).get("wall_seconds"), "npz": js.with_suffix(".npz").as_posix()})
    path = Path(out) / "index.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path
