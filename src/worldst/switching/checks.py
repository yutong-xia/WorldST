"""Replay consistency checks of a stored power or water day. Reads only stored records (no simulator).

* repeats: the baseline equals its repeat, and each branch point's repeat equals its original, in every stored array
  (bitwise, NaN equal to NaN);
* prefix: every branch equals the baseline in every state channel up to its branch point (recomputed here, and the
  sidecar's `prefix_equals_baseline` agrees).

* record: when Record trajectories are stored (`worldst.record`; part of the hosted data), all four policies of the
  domain must be there, each with its sidecar, the baseline's complete frame grid, arrays of that length, a command
  that follows its recorded outages, and (no_action) the baseline's state. None stored is reported as not included
  (pass) unless `require_record`; some but not all is a failure.

Every check returns per-item results and fails closed when no repeat pair is present.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import store as S


def _differs(a: dict[str, np.ndarray], b: dict[str, np.ndarray], keys, rows_a: Any = slice(None),
             rows_b: Any = slice(None)) -> list[str]:
    bad = []
    for k in keys:
        if k not in a or k not in b:
            bad.append(k)
            continue
        x, y = np.asarray(a[k])[rows_a], np.asarray(b[k])[rows_b]
        same = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f" else np.array_equal(x, y))
        if not same:
            bad.append(k)
    return bad


def check_record(ddir: Path, day: dict[str, Any], base: dict[str, np.ndarray], keys: tuple[str, ...],
                  require: bool = False) -> dict[str, Any]:
    """Record trajectories of a power or water day against the expected list of policies (4 per day)."""
    from .record import POLICIES
    domain = day["domain"]
    expected = [f"behaviour_{p}" for p in POLICIES[domain]]
    present = [rid for rid in expected if S.replay_done(ddir, rid)]
    partial = [rid for rid in expected if rid not in present and any(p.exists() for p in S.replay_paths(ddir, rid))]
    if not present and not partial:
        return {"pass": not require, "n": 0, "expected": len(expected),
                "status": "Record trajectories not included (generate them with worldst.record)"}
    n_native = len(base["frame_t"]) - (1 if domain == "power" else 0)
    state_keys = [k for k in keys + ("valid",) if k in base]
    items = [{"replay_id": rid, "pass": False, "problems": ["missing or incomplete (npz and json)"]}
             for rid in expected if rid not in present]
    for rid in present:
        policy = rid[len("behaviour_"):]
        arr, meta = S.read_replay(ddir, rid)
        bad = []
        if not np.array_equal(arr.get("frame_t"), base["frame_t"]):
            bad.append("frame_t is not the baseline's frame grid")
        for k in state_keys:
            if k not in arr:
                bad.append(f"{k} missing")
            elif len(arr[k]) != len(base["frame_t"]):
                bad.append(f"{k} has {len(arr[k])} frames, not {len(base['frame_t'])}")
        for field, want in (("replay_id", rid), ("kind", "behaviour"), ("policy", policy),
                            ("day_seed", day["day"]["seed"]), ("domain", domain)):
            if meta.get(field) != want:
                bad.append(f"sidecar {field} is {meta.get(field)!r}, not {want!r}")
        if (meta.get("outcome") or {}).get("class") not in ("complete", "physical_termination"):
            bad.append(f"outcome {(meta.get('outcome') or {}).get('class')!r}")
        cmd = arr.get("command_step")
        if cmd is None or cmd.shape != (n_native, len(day["network"]["unit_names"])):
            bad.append(f"command_step shape {None if cmd is None else cmd.shape}, expected "
                       f"{(n_native, len(day['network']['unit_names']))}")
        else:
            want = np.zeros_like(cmd)
            for u, a, b in meta.get("holds", []):
                want[int(a):int(b), int(u)] = 1
            if not np.array_equal(cmd, want):
                bad.append("command_step does not follow the recorded holds")
        if policy == "no_action" and not bad and _differs(arr, base, state_keys):
            bad.append(f"no_action differs from the baseline on {_differs(arr, base, state_keys)}")
        items.append({"replay_id": rid, "pass": not bad, "problems": bad})
    return {"pass": all(i["pass"] for i in items), "n": len(present), "expected": len(expected), "items": items}


def run_checks(ddir: Path, require_record: bool = False) -> dict[str, Any]:
    """Every check of one stored day (reads only)."""
    ddir = Path(ddir)
    day = json.loads((ddir / "day.json").read_text())
    if day.get("status") != "complete":
        raise SystemExit(f"{ddir}: day status {day.get('status')}, nothing to check")
    ids = set(day["replay_ids"])
    state_keys = (("rho_pct", "line_status", "p_or_mw", "load_p_mw", "gen_p_mw", "served_load_mw", "timestep_overflow",
                   "cooldown_line") if day["domain"] == "power" else
                  ("flow_lps", "link_status", "pressure_m", "demand_lps", "tank_level_m"))
    row = (lambda f: f) if day["domain"] == "power" else (lambda f: f - 1)
    base, _ = S.read_replay(ddir, "baseline")
    pairs = [("baseline", "baseline_repeat")] if "baseline_repeat" in ids else []
    pairs += [(rid[:-len("__repeat")], rid) for rid in sorted(ids) if rid.endswith("__repeat") and rid[:-len("__repeat")] in ids]
    repeats = []
    for a_id, b_id in pairs:
        a, _ = S.read_replay(ddir, a_id)
        b, _ = S.read_replay(ddir, b_id)
        bad = _differs(a, b, sorted(set(a) | set(b)))
        repeats.append({"original": a_id, "repeat": b_id, "pass": not bad, "differs": bad})
    prefix = []
    for rid in sorted(ids - {"baseline", "baseline_repeat"}):
        arr, meta = S.read_replay(ddir, rid)
        upto = arr["frame_t"] <= int(meta["root_step"])
        bad = _differs(arr, base, state_keys + ("valid",), upto, [row(int(f)) for f in arr["frame_t"][upto]])
        flag = bool(meta.get("prefix_equals_baseline"))
        prefix.append({"replay_id": rid, "pass": not bad and flag, "differs": bad, "sidecar_flag": flag,
                       "frames": int(upto.sum())})
    if day.get("repeats_included", True):
        rep = {"pass": bool(repeats) and all(i["pass"] for i in repeats), "n": len(repeats), "items": repeats}
    else:
        rep = {"pass": True, "n": 0, "status": "repeats not included in the distributed data; a day generated with "
                                               "worldst.generate has them"}
    checks = {"repeats": rep,
              "prefix": {"pass": all(i["pass"] for i in prefix), "n": len(prefix), "items": prefix},
              "record": check_record(ddir, day, base, state_keys, require_record)}
    result = {"day_seed": day["day"]["seed"], "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": checks,
              "outcome_counts": day.get("outcome_counts"), "pass": all(c["pass"] for c in checks.values())}
    return result
