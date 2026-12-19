"""Replay consistency checks of a stored traffic day. Reads only stored records (no simulator).

* repeats: each registered repeat reproduces its original at every observation, applied phase, cost term, departure
  and state hash (the baseline and one plan per branch point);
* prefix: branches that share an action prefix are identical up to their first differing decision;
* demand: every replay uses the day's flow file, and departures equal the baseline's up to the divergence;
* hashes: the simulator state hash of every branch equals the baseline's at each check time before it diverges;
* plan: the phases written every second equal the stored plan and the plan recompiled from the stored command;
* snapshot (snapshot-mode days, WorldST-T196): each branch point's restored branch equals its full replay from t = 0
  in every stored array, and every replay carries the day's hash version.

Every check returns per-item results and fails closed when an expected pair is missing."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .plan import compile_plan, fixed_plan
from .store import read_day, read_replay

SERIES = ("lane_count", "lane_wait", "frame_t")


def _hashes(arrays: dict[str, np.ndarray]) -> dict[int, str]:
    return dict(zip(arrays["hash_steps"].tolist(), arrays["hash_values"].tolist()))


def _mismatch_series(a: dict, b: dict, limit_t: int | None) -> list[str]:
    """Names of series that differ between two replays up to `limit_t` (all frames when None)."""
    out = []
    if limit_t is None:
        ia, ib = slice(None), slice(None)
        if not np.array_equal(a["frame_t"], b["frame_t"]):
            return ["frame_t"]
    else:
        ta, tb = a["frame_t"], b["frame_t"]
        common = np.intersect1d(ta[ta <= limit_t], tb[tb <= limit_t])
        ia, ib = np.isin(ta, common), np.isin(tb, common)
        if common.size == 0:
            return ["no_common_frames"]
    for name in ("lane_count", "lane_wait"):
        if not np.array_equal(a[name][ia], b[name][ib]):
            out.append(name)
    return out


def _hash_mismatch(a: dict, b: dict, limit_t: int | None) -> tuple[list[int], int]:
    ha, hb = _hashes(a), _hashes(b)
    steps = [t for t in sorted(set(ha) | set(hb)) if limit_t is None or t <= limit_t]
    bad = [t for t in steps if ha.get(t) != hb.get(t)]
    return bad, len(steps)


def limit_of(meta: dict, dec: int) -> int:
    """Last second up to which a replay must coincide with the day baseline."""
    k = meta["action_meta"]["divergence_decision"] if meta.get("action_meta") else None
    if meta["kind"] == "baseline_repeat":
        return meta["run"]["total_steps"]
    if meta["kind"] == "behaviour":
        return meta["recipe"]["control_start_step"]
    if k is None:
        raise ValueError(f"{meta['replay_id']}: no divergence decision")
    return meta["recipe"]["root_step"] + dec * k


NOT_INCLUDED = "repeats not included in the distributed data; a day generated with worldst.generate has them"


def check_repeats(ddir: Path, day: dict) -> dict:
    if not day.get("repeats_included", True):
        return {"pass": True, "n": 0, "status": NOT_INCLUDED}
    out = _summary(_repeat_items(ddir, day["probes"]["repeats"]), day["expected"]["repeats"])
    out["pass"] = bool(out["pass"] and out["n"] > 0)          # a day without any repeat pair is not checked
    return out


def _repeat_items(ddir: Path, pairs: list[dict]) -> list[dict]:
    items = []
    for pair in pairs:
        a, ma = read_replay(ddir, pair["original"])
        b, mb = read_replay(ddir, pair["repeat"])
        bad = _mismatch_series(a, b, None)
        bad_h, n_h = _hash_mismatch(a, b, None)
        for k in ("phase_applied_1s", "action_command"):
            if not np.array_equal(a[k], b[k]):
                bad.append(k)
        for k in (k for k in a if k.startswith("cost_")):
            if not np.array_equal(a[k], b[k]):
                bad.append(k)
        if ma["departure_digest"] != mb["departure_digest"]:
            bad.append("departure_digest")
        ok = not bad and not bad_h and (n_h > 0 or pair.get("allow_no_hashes", False))
        items.append({**pair, "pass": ok, "mismatched_series": bad, "mismatched_hash_steps": bad_h, "n_hashes": n_h})
    return items


def snapshot_audit(ddir: Path, pairs: list[dict]) -> dict:
    """Restored branch = full replay from t=0 for each (original, repeat) pair of a snapshot-mode day: every array, the
    cost series, the departure digest and every recorded state hash identical (the repeat comparison). Also called by
    `generate` when the day is written (day.json `snapshot_audit`)."""
    items = _repeat_items(ddir, pairs)
    for it in items:
        modes = [read_replay(ddir, it[k])[1].get("replay_mode") for k in ("original", "repeat")]
        it["modes"] = modes
        it["pass"] = bool(it["pass"] and modes == ["snapshot", "full_replay_audit"])
    return {"pass": bool(items and all(i["pass"] for i in items)), "n": len(items), "items": items}


def check_snapshot(ddir: Path, day: dict) -> dict:
    if day.get("branch_mode") != "snapshot":
        return {"pass": True, "status": "not applicable: every branch is a full replay"}
    if not day.get("repeats_included", True):
        rec = day["snapshot_audit"]
        return {"pass": bool(rec["pass"]), "n": rec["n"], "status": "recorded at generation; " + NOT_INCLUDED}
    pairs = [p for p in day["probes"]["repeats"] if p.get("kind") != "baseline"]
    audit = snapshot_audit(ddir, pairs)
    versions = sorted({read_replay(ddir, rid)[1].get("state_hash_version") for rid in day["replay_ids"]})
    one_version = versions == [day.get("state_hash_version")]
    expected = len(pairs) if day.get("partial") else len(day["roots"])
    ok = audit["pass"] and audit["n"] == expected and one_version
    return {"pass": bool(ok), "n": audit["n"], "expected": expected, "complete": audit["n"] == expected,
            "hash_versions": versions, "items": audit["items"]}


def check_prefix(ddir: Path, day: dict) -> dict:
    dec = day["clock"]["decision_seconds"]
    items = []
    for pair in day["probes"]["prefix_pairs"]:
        a, ma = read_replay(ddir, pair["a"])
        b, mb = read_replay(ddir, pair["b"])
        k = pair["diverge_decision"]
        limit = ma["recipe"]["root_step"] + dec * k
        ca, cb = np.asarray(a["action_command"]), np.asarray(b["action_command"])
        registered = bool(np.array_equal(ca[:k], cb[:k]) and not np.array_equal(ca[k:k + 1], cb[k:k + 1]))
        bad = _mismatch_series(a, b, limit)
        bad_h, n_h = _hash_mismatch(a, b, limit)
        items.append({**pair, "pass": registered and not bad and not bad_h and n_h > 0, "prefix_registered": registered,
                      "mismatched_series": bad, "mismatched_hash_steps": bad_h, "n_hashes": n_h})
    return _summary(items, day["expected"]["prefix_pairs"])


def _route_map(arrays: dict, lo: int, hi: int) -> dict[str, tuple[int, str]]:
    sel = (arrays["dep_entry"] > lo) & (arrays["dep_entry"] <= hi)
    return {v: (int(e), r) for v, e, r in zip(arrays["dep_id"][sel].tolist(), arrays["dep_entry"][sel].tolist(),
                                              arrays["dep_route"][sel].tolist())}


def check_demand(ddir: Path, day: dict) -> dict:
    """Same flow hash everywhere; departure logs identical to the day baseline up to divergence; later entry-time
    shifts are reported, not failed (queue spillback may delay an entry after branches diverge)."""
    dec = day["clock"]["decision_seconds"]
    base, _ = read_replay(ddir, day["baseline_id"])
    items = []
    for rid in day["replay_ids"]:
        arr, meta = read_replay(ddir, rid)
        flow_ok = meta["flow_sha256"] == day["flow"]["sha256"]
        lo, total = meta["run"]["log_from_step"], meta["run"]["total_steps"]
        limit = limit_of(meta, dec) if rid != day["baseline_id"] else total
        mine, ref = _route_map(arr, lo, total), _route_map(base, lo, total)
        pre_m = {v: x for v, x in mine.items() if x[0] <= limit}
        pre_r = {v: x for v, x in ref.items() if x[0] <= limit}
        pre_ok = pre_m == pre_r
        route_conflict = [v for v in mine.keys() & ref.keys() if mine[v][1] != ref[v][1]]
        shifted = sum(1 for v in mine.keys() & ref.keys() if mine[v][0] != ref[v][0])
        items.append({"replay_id": rid, "pass": flow_ok and pre_ok and not route_conflict, "flow_sha256_ok": flow_ok,
                      "departures_identical_before_divergence": pre_ok, "route_conflicts": len(route_conflict),
                      "post_divergence_entry_shifts": shifted, "limit_step": limit})
    return _summary(items, len(day["replay_ids"]))


def check_hashes(ddir: Path, day: dict) -> dict:
    dec = day["clock"]["decision_seconds"]
    base, _ = read_replay(ddir, day["baseline_id"])
    items = []
    for rid in day["replay_ids"]:
        if rid == day["baseline_id"]:
            continue
        arr, meta = read_replay(ddir, rid)
        if arr["hash_steps"].size == 0:
            continue                                        # behaviour trajectories record no hashes
        limit = limit_of(meta, dec)
        bad_h, n_h = _hash_mismatch(arr, base, limit)
        # the baseline holds hashes at every candidate time; steps outside this replay's list are not compared
        mine = set(arr["hash_steps"].tolist())
        bad_h = [t for t in bad_h if t in mine]
        n_cmp = len([t for t in mine if t <= limit])
        bad = _mismatch_series(arr, base, limit)
        items.append({"replay_id": rid, "pass": not bad_h and not bad and n_cmp > 0, "limit_step": limit,
                      "n_hashes_compared": n_cmp, "mismatched_hash_steps": bad_h, "mismatched_series": bad})
    return _summary(items, None)


def check_plan(ddir: Path, day: dict) -> dict:
    clock = day["clock"]
    width = clock["width"] if isinstance(clock["width"], int) else tuple(clock["width"])
    cycle, dec = tuple(clock["cycle"]), clock["decision_seconds"]
    # Phase 0 may appear only when the fixed cycle itself contains it (WorldST-T196: 5 s per 245 s cycle).
    phase0_in_cycle = 0 in cycle
    items = []
    for rid in day["replay_ids"]:
        arr, meta = read_replay(ddir, rid)
        applied, plan = arr["phase_applied_1s"], arr["phase_plan_1s"]
        a, total = meta["run"]["record_from_step"], meta["run"]["total_steps"]
        n = applied.shape[1]
        cmd = arr["action_command"]
        start = meta["recipe"].get("root_step") if meta["kind"] != "behaviour" else meta["recipe"]["control_start_step"]
        expected = (compile_plan(cmd, start, total, cycle, width, dec)
                    if cmd.size else fixed_plan(total, n, cycle, width))[a:]
        source = meta["run"]["applied_source"]
        items.append({"replay_id": rid, "applied_source": source,
                      # with "written_command" this is plan-vs-written-command consistency only, not an independent
                      # check that CityFlow executed the phases; "engine_readback" makes it an execution check
                      "check": "plan_vs_engine_phase" if source == "engine_readback" else "plan_vs_written_command",
                      "pass": bool(np.array_equal(applied, plan) and np.array_equal(plan, expected)),
                      "applied_equals_plan": bool(np.array_equal(applied, plan)),
                      "plan_equals_recompiled": bool(np.array_equal(plan, expected)),
                      "phase0_used": bool((applied == 0).any())})
        items[-1]["pass"] = items[-1]["pass"] and (phase0_in_cycle or not items[-1]["phase0_used"])
    return _summary(items, len(day["replay_ids"]))


def _summary(items: list[dict], expected: int | None) -> dict:
    complete = expected is None or len(items) >= expected
    return {"pass": bool(complete and all(i["pass"] for i in items)), "n": len(items), "expected": expected,
            "complete": complete, "items": items}


def run_checks(ddir: Path) -> dict[str, Any]:
    """Every check of one stored day (reads only)."""
    ddir = Path(ddir)
    day = read_day(ddir)
    checks = {"repeats": check_repeats(ddir, day), "prefix": check_prefix(ddir, day), "demand": check_demand(ddir, day),
              "hashes": check_hashes(ddir, day), "plan": check_plan(ddir, day), "snapshot": check_snapshot(ddir, day)}
    result = {"day_seed": day["day_seed"], "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "checks": checks, "pass": all(c["pass"] for c in checks.values())}
    return result
