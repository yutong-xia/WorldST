"""Reading generated WorldST days: OUT/day_<seed>/day.json, OUT/day_<seed>/replays/<replay_id>.npz|.json, OUT/index.csv.

A branch point groups the reference branch (the day baseline, which runs the reference plan through the branch point's
whole future) and the alternative plans replayed from it. Branch arrays and the baseline share the time axis
`frame_t` (traffic: seconds of simulated time; power and water: frame index), so the response of a plan is the
difference of the two arrays at equal `frame_t`.

`BranchPoint.history`, `future` and `response` read arrays with one row per frame (first dimension `len(frame_t)`) and,
for traffic, the two kinds below; any other array (the departure log `dep_id`, `dep_entry`, `dep_route`, the hash lists
`hash_steps`, `hash_values`, the decision list `action_command`, ...) has no frame axis, and these accessors refuse it
with a ValueError. `BranchPoint.departures` reads the departure log.

Two kinds of traffic arrays are not plain per-frame arrays, and `BranchPoint.history`, `future` and `response` align them:
- per-second arrays (`*_1s`, e.g. `phase_applied_1s`) have one row per simulated second from the replay's record start
  (0 for the baseline, the start of the stored history for a branch). At a frame ending at second t they give the row of
  second t, the last second of the frame; `BranchPoint.seconds` returns the rows of any range of seconds.
- cumulative counters (`cost_*_cum`) count from the replay's own log start, which differs between the baseline and a
  branch. They are returned as the count since the branch point (0 at the branch point), so branch and baseline agree.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

STATE_KEYS = {"traffic": ("lane_count", "lane_wait"), "power": ("rho_pct", "served_load_mw"), "water": ("flow_lps",)}
FUTURE_FRAMES = {"traffic": 48, "power": 64, "water": 32}
EVENT_PREFIXES = ("dep_", "hash_")           # event and sample lists: one row per departure or per hash step
EVENT_KEYS = {"action_command"}              # one row per decision
ZERO_WHEN_INVALID = {"served_load_mw"}   # after a blackout no load is served: the stored 0 is a value, not a gap


def is_per_second(key: str) -> bool:
    return key.endswith("_1s")


def is_cumulative(key: str) -> bool:
    return key.startswith("cost_") and key.endswith("_cum")


def departures(arrays: dict[str, np.ndarray], first: int, last: int) -> dict[str, tuple[int, str]]:
    """The departure log of a traffic replay for the entries in (first, last] seconds: {vehicle id: (entry time, route)}.
    The log is an event list (one row per departing vehicle), not a frame array."""
    entry = np.asarray(arrays["dep_entry"])
    sel = (entry > int(first)) & (entry <= int(last))
    return {v: (int(e), r) for v, e, r in zip(np.asarray(arrays["dep_id"])[sel].tolist(), entry[sel].tolist(),
                                              np.asarray(arrays["dep_route"])[sel].tolist())}


def second_rows(arrays: dict[str, np.ndarray], key: str, seconds: np.ndarray, obs: int) -> np.ndarray:
    """Rows of the per-second array `arrays[key]` for the seconds ending at `seconds` (row i holds second a + i + 1, where
    a is the record start: the stored frames end at a + obs, a + 2 obs, ...)."""
    ft = np.asarray(arrays["frame_t"])
    x = np.asarray(arrays[key])
    a = int(ft[0]) - obs
    if a < 0 or len(x) != int(ft[-1]) - a:
        raise ValueError(f"{key}: {len(x)} rows do not cover seconds {a + 1}..{int(ft[-1])}")
    rows = np.asarray(seconds, dtype=np.int64) - 1 - a
    if rows.size and (rows.min() < 0 or rows.max() >= len(x)):
        raise ValueError(f"{key}: seconds {int(np.min(seconds))}..{int(np.max(seconds))} outside the stored "
                         f"{a + 1}..{int(ft[-1])}")
    return x[rows]


def read_replay(ddir: Path, replay_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    base = Path(ddir) / "replays" / replay_id
    with np.load(base.with_suffix(".npz"), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return arrays, json.loads(base.with_suffix(".json").read_text())


def read_index(out: Path) -> list[dict[str, str]]:
    """Rows of OUT/index.csv (one per replay, with its plan descriptors and file path)."""
    with open(Path(out) / "index.csv", newline="") as f:
        return list(csv.DictReader(f))


@dataclass
class BranchPoint:
    day: "Day"
    record: dict[str, Any]                   # the root record of day.json
    reference: dict[str, np.ndarray]         # arrays of the day baseline
    branch_ids: list[str]                    # replays of this branch point (alternative plans, singletons, repeat)

    @property
    def root_id(self) -> str:
        return self.record["root_id"]

    @property
    def step(self) -> int:
        """The branch point: seconds of simulated time (traffic) or frame index (power, water)."""
        return int(self.record["step"])

    def branch(self, replay_id: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Arrays and sidecar of one replay of this branch point; any other identifier (another branch point's, the
        baseline, a typo) is refused."""
        if replay_id not in self.branch_ids:
            raise ValueError(f"{replay_id!r} is not a replay of branch point {self.root_id}")
        return read_replay(self.day.dir, replay_id)

    def future(self, arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
        """`arrays[key]` at the frames after the branch point, (F, ...); per-second and cumulative traffic arrays are
        aligned as described in the module docstring."""
        ft = np.asarray(arrays["frame_t"])
        want = self.future_frames()
        pos = np.searchsorted(ft, want)
        if np.any(pos >= len(ft)) or not np.array_equal(ft[np.minimum(pos, len(ft) - 1)], want):
            raise ValueError(f"{self.root_id}: the future frames are not all stored")
        return self._at(arrays, key, ft[pos], pos)

    def history(self, arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
        """`arrays[key]` at the stored frames up to and including the branch point; per-second and cumulative traffic
        arrays are aligned as described in the module docstring."""
        ft = np.asarray(arrays["frame_t"])
        pos = np.flatnonzero(ft <= self.step)
        return self._at(arrays, key, ft[pos], pos)

    def seconds(self, arrays: dict[str, np.ndarray], key: str, first: int, last: int) -> np.ndarray:
        """Rows of a per-second traffic array (`*_1s`) for the seconds ending at first..last (inclusive)."""
        if not is_per_second(key):
            raise ValueError(f"{key} is not a per-second array")
        return second_rows(arrays, key, np.arange(int(first), int(last) + 1), self._obs())

    def departures(self, arrays: dict[str, np.ndarray], first: int, last: int) -> dict[str, tuple[int, str]]:
        """{vehicle id: (entry time, route)} of the departures entered in (first, last] seconds of a traffic replay."""
        return departures(arrays, first, last)

    def _obs(self) -> int:
        return int(self.day.doc["clock"]["observe_seconds"])

    def _at(self, arrays: dict[str, np.ndarray], key: str, frames: np.ndarray, pos: np.ndarray) -> np.ndarray:
        if is_per_second(key):
            return second_rows(arrays, key, frames, self._obs())
        x = np.asarray(arrays[key])
        if x.ndim == 0 or x.shape[0] != len(arrays["frame_t"]) or key.startswith(EVENT_PREFIXES) or key in EVENT_KEYS:
            raise ValueError(f"{key} has no frame axis (shape {x.shape}, {len(arrays['frame_t'])} frames): use "
                             "`departures` for the departure log; hash and decision lists are read from the arrays")
        x = x[pos]
        if is_cumulative(key):
            ft = np.asarray(arrays["frame_t"])
            i = int(np.searchsorted(ft, self.step))
            if i >= len(ft) or int(ft[i]) != self.step:
                raise ValueError(f"{self.root_id}: {key} has no frame at the branch point")
            x = x.astype(np.float64) - float(np.asarray(arrays[key])[i])
        return x

    def future_frames(self) -> np.ndarray:
        f = FUTURE_FRAMES[self.day.domain]
        if self.day.domain == "traffic":
            obs = int(self.day.doc["clock"]["observe_seconds"])
            return self.step + obs * np.arange(1, f + 1)
        return self.step + np.arange(1, f + 1)

    def response(self, replay_id: str, key: str) -> np.ndarray:
        """Branch minus reference of `key` over the future frames. Where a power or water frame is not valid (power: after
        a blackout) the response is NaN, except for `served_load_mw`, whose stored 0 there gives the load lost."""
        arr, _ = self.branch(replay_id)
        d = self.future(arr, key).astype(np.float64) - self.future(self.reference, key).astype(np.float64)
        if "valid" in arr and key not in ZERO_WHEN_INVALID:
            v = self.future(arr, "valid")
            d[~v] = np.nan
        return d


class Day:
    """One generated day."""

    def __init__(self, ddir: str | Path):
        self.dir = Path(ddir)
        self.doc = json.loads((self.dir / "day.json").read_text())
        self._base: dict[str, np.ndarray] | None = None

    @property
    def domain(self) -> str:
        return "traffic" if "clock" in self.doc else self.doc["domain"]

    @property
    def subset(self) -> str:
        """The subset name (`WorldST-W40`). Power and water days store it; the traffic day files do not, and the subset
        follows from the number of intersections (T16, T196)."""
        if self.domain == "traffic":
            return f"WorldST-T{len(self.doc['network']['nodes'])}"
        return str(self.doc["subset"])

    @property
    def seed(self) -> int:
        return int(self.doc["day_seed"]) if self.domain == "traffic" else int(self.doc["day"]["seed"])

    @property
    def role(self) -> str:
        return self.doc["role"] if self.domain == "traffic" else self.doc["day"]["role"]

    def baseline(self) -> dict[str, np.ndarray]:
        if self._base is None:
            self._base = read_replay(self.dir, "baseline")[0]
        return self._base

    def release(self) -> None:
        """Drop the cached baseline (it is read again on the next use); a caller that goes through many days calls this
        after each day, so that one day's arrays are in memory at a time."""
        self._base = None

    def branch_points(self) -> Iterator[BranchPoint]:
        ids = self.doc["replay_ids"]
        for rec in self.doc.get("roots", []):
            mine = [r for r in ids if r.startswith(rec["root_id"] + "__")]
            yield BranchPoint(self, rec, self.baseline(), mine)


def days(out: str | Path, role: str | None = None) -> list[Day]:
    """The complete days under a subset directory, optionally of one split (train, val, test), in seed order."""
    out_days = []
    for p in sorted(Path(out).glob("day_*/day.json"), key=lambda p: int(p.parent.name[4:])):
        d = Day(p.parent)
        if d.domain != "traffic" and d.doc.get("status") != "complete":
            continue
        if role is None or d.role == role:
            out_days.append(d)
    return out_days
