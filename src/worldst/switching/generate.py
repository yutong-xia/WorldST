"""Generate one power or water day (WorldST-P59, -P186, -W40, -W119): the day baseline and its repeat, then every
branch of the four branch points, each one replay from the start of the day.

Wave 1: baseline and baseline_repeat (power: `time.baseline_steps` steps from the chronic start; water: all bins, with
the required demand stored for the evaluator). The day is rejected (day.json with `status`, exit code 3) if the
baseline terminates or (exit code 4) if the two baselines differ bitwise. Branch points are chosen from the baseline
only. Wave 2: the designs of the branch points (`design.build_root`; the legal mask and the static operating rules are
applied before any branch runs) and one replay per kept plan. Each branch records the 24 h of history up to its branch
point and the 16 decisions after it, its outcome class, and whether its frames up to the branch point equal the
baseline bitwise (a mismatch makes it invalid, reason `prefix_mismatch`). A stored replay is never overwritten.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..common import (arrays_fingerprint, check_run_fingerprint, config_fingerprint, config_path, matches, run_pool,
                      worker_count)
from . import design as D
from . import store as S
from .plan import static_legality


def domain_module(cfg: dict[str, Any]) -> Any:
    if cfg["domain"] == "power":
        from . import power as M
    elif cfg["domain"] == "water":
        from . import water as M
    else:
        raise SystemExit(f"unknown domain {cfg['domain']}")
    return M


def load_context(cfg: dict[str, Any], grid2op_data: str | None = None) -> Any:
    M = domain_module(cfg)
    return M.load_context(cfg, grid2op_data) if cfg["domain"] == "power" else M.load_context(cfg)


def day_row(cfg: dict[str, Any], seed: int) -> tuple[dict[str, Any], int]:
    """The day's configuration row and its order in the day list."""
    for i, r in enumerate(cfg["days"]):
        if int(r["seed"]) == seed:
            return r, i
    raise SystemExit(f"day seed {seed} is not listed in the configuration")


def arrays_equal(a: dict[str, np.ndarray], b: dict[str, np.ndarray], keys: tuple[str, ...],
                 rows_a: Any = slice(None), rows_b: Any = slice(None)) -> list[str]:
    """Keys whose arrays differ bitwise (NaN equal to NaN) on the given rows."""
    bad = []
    for k in keys:
        x, y = np.asarray(a[k])[rows_a], np.asarray(b[k])[rows_b]
        same = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind == "f"
                                       else np.array_equal(x, y))
        if not same:
            bad.append(k)
    return bad


def baseline_spec(M: Any, cfg: dict[str, Any], row: dict[str, Any], ctx: Any, rid: str) -> Any:
    if cfg["domain"] == "power":
        return M.PowerSpec(rid, ctx.inventory[row["chronic"]], int(cfg["time"]["baseline_steps"]), record_from=0)
    return M.WaterSpec(rid, int(row["seed"]), record_from=1, record_to=ctx.n_bins, with_required=True)


def branch_spec(M: Any, cfg: dict[str, Any], row: dict[str, Any], ctx: Any, rid: str, root: int,
                command: np.ndarray) -> Any:
    t = cfg["time"]
    spd, H, hist = int(t["steps_per_decision"]), int(t["decisions_per_branch"]), int(t["history_frames"])
    if cfg["domain"] == "power":
        return M.PowerSpec(rid, ctx.inventory[row["chronic"]], root + H * spd, record_from=root - hist + 1,
                           command=command, root_step=root, spd=spd)
    return M.WaterSpec(rid, int(row["seed"]), record_from=root - hist + 1, record_to=root + H * spd, command=command,
                       root_step=root, spd=spd)


def root_inputs(cfg: dict[str, Any], M: Any, ctx: Any, base: dict[str, np.ndarray]) -> dict[str, Any]:
    """Candidate root steps, root size and stress, the per-frame status/cooldown/maintenance arrays and the rule score,
    all from the baseline. Baseline rows: power frame f -> row f; water frame f -> row f - 1."""
    t = cfg["time"]
    spd, H, hist = int(t["steps_per_decision"]), int(t["decisions_per_branch"]), int(t["history_frames"])
    rc = t["root_candidates"]
    if cfg["domain"] == "power":
        day, minute = M.step_clock(base["clock"])
        last = int(base["frame_t"][-1])
        steps = D.candidate_roots(day, minute, int(t["root_day_index"]), rc["start_hour"], rc["end_hour"],
                                  int(rc["step_minutes"]), hist, H * spd, last, first_frame=0)
        row = lambda f: f
        size = [float(base["served_load_mw"][row(s)]) for s in steps]
        stress = [float(np.nanmax(base["rho_pct"][row(s)])) for s in steps]
        return {"steps": steps, "size": size, "stress": stress, "row": row, "status": base["line_status"],
                "cooldown": base["cooldown_line"], "next_maint": base["next_maintenance"],
                "dur_maint": base["duration_maintenance"], "score_key": "rho_pct", "score_abs": False,
                "clock": {s: [int(x) for x in base["clock"][s]] for s in steps}}
    n_bins = ctx.n_bins
    day, minute = M.step_clock(n_bins + 1)
    steps = D.candidate_roots(day, minute, int(t["root_day_index"]), rc["start_hour"], rc["end_hour"],
                              int(rc["step_minutes"]), hist, H * spd, n_bins, first_frame=1)
    row = lambda f: f - 1
    pos = [ctx.junction_names.index(j) for j in ctx.positive_junctions]
    size = [float(base["required_lps"][row(s)][pos].sum()) for s in steps]
    stress = [-float(base["tank_level_m"][row(s)].min()) for s in steps]
    return {"steps": steps, "size": size, "stress": stress, "row": row, "status": base["link_status"],
            "cooldown": None, "next_maint": None, "dur_maint": None, "score_key": "flow_lps", "score_abs": True,
            "clock": {s: [int(day[s]), int(minute[s])] for s in steps}}


def network_doc(ctx: Any) -> dict[str, Any]:
    g = ctx.graph
    doc = {"domain": g.domain, "unit_names": g.unit_names, "node_names": g.node_names,
           "endpoints": g.endpoints.tolist(), "source_nodes": list(g.source_nodes), "demand_nodes": list(g.demand_nodes),
           "static": g.static}
    if g.domain == "water":
        doc.update({"junction_names": ctx.junction_names, "positive_junctions": ctx.positive_junctions,
                    "tank_names": ctx.tank_names, "node_types": ctx.node_types})
    return doc


def read_locations(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], bytes]:
    raw = config_path(cfg, cfg["locations"]["file"]).read_bytes()
    return json.loads(raw)["locations"], raw


def design_day(cfg: dict[str, Any], ctx: Any, M: Any, row: dict[str, Any], order: int,
               base: dict[str, np.ndarray]) -> dict[str, Any]:
    """Branch points and their plans, from the baseline only: specs, sidecar metadata and one record per branch point."""
    t = cfg["time"]
    seed = int(row["seed"])
    spd, H = int(t["steps_per_decision"]), int(t["decisions_per_branch"])
    ri = root_inputs(cfg, M, ctx, base)
    roots = D.select_roots(ri["steps"], np.asarray(ri["size"]), np.asarray(ri["stress"]), cfg["roots"]["kinds"])
    locations, loc_raw = read_locations(cfg)
    pool = D.pool_units(row["role"], cfg["locations"]["pools"], locations, ctx.graph.unit_names)
    specs, metas, root_docs = [], {}, []
    day_info = {"seed": seed, "role": row["role"], "order": order,
                **({"chronic": row["chronic"], "env_index": ctx.inventory[row["chronic"]]} if "chronic" in row else {})}
    for ridx, root in enumerate(roots):
        r = root["step"]
        rid_root = f"d{seed}_r{ridx}_{root['kind']}_{r}"
        g = order * int(cfg["roots"]["per_day"]) + ridx
        win = slice(ri["row"](r), ri["row"](r + H * spd) + 1)
        legal, illegal = D.legal_mask(pool, win, ri["status"], ri["cooldown"], ri["next_maint"], ri["dur_maint"],
                                      ri["row"](r), H * spd)
        base_out = [int(u) for u in np.nonzero((ri["status"][win] <= 0).any(axis=0))[0]]
        score = base[ri["score_key"]][ri["row"](r)].astype(np.float64)
        score = np.abs(score) if ri["score_abs"] else score
        rng = np.random.default_rng([seed, ridx, D.DESIGN_PURPOSE])
        keep, slot = D.rotation_keep(cfg["design"].get("root_rotation"), order, ridx)
        des = D.build_root(rng, ctx.graph, legal, illegal, base_out, score, g, H, spd, ctx.rules, cfg["design"], rid_root,
                           keep=keep)
        for c in des.candidates:
            if static_legality(c.command, spd, ctx.rules["max_status_changed"], ctx.rules["cooldown_steps"]):
                raise RuntimeError(f"{c.candidate_id} passed the design but breaks the rules")
            rid = f"{rid_root}__{c.candidate_id}"
            kind = ("repeat" if c.candidate_id.endswith("__repeat") else
                    "singleton" if c.group in ("singleton", "spatial_singleton") else "candidate")
            specs.append(branch_spec(M, cfg, row, ctx, rid, r, c.command))
            metas[rid] = {"replay_id": rid, "day_seed": seed, "domain": cfg["domain"], "kind": kind, "root_id": rid_root,
                          "root_step": r, "candidate_id": c.candidate_id,
                          "action_meta": D.action_meta(c, spd, t["horizons_decisions"]),
                          "recipe": {"day": day_info, "root_step": r, "command": c.command.tolist()}}
        groups: dict[str, list[str]] = {}
        for c in des.candidates:
            for key in ("rank_set_id", "sched_set_id"):
                if key in c.attrs and c.group in ("rank", "sched") and not c.candidate_id.endswith("__repeat"):
                    groups.setdefault(c.attrs[key], []).append(f"{rid_root}__{c.candidate_id}")
        root_docs.append({"root_id": rid_root, "root_index": ridx, "global_root_index": g, **root,
                          "clock": ri["clock"][r], "legal_units": des.legal_units,
                          "illegal_units": {str(k): v for k, v in des.illegal_units.items()},
                          "baseline_out_units": des.base_out, "excluded": des.excluded, "draws": des.draws,
                          "sets": groups, "members": [f"{rid_root}__{c.candidate_id}" for c in des.candidates],
                          **({"rotation_slot": slot} if slot is not None else {})})
    return {"roots": roots, "ri": ri, "pool": pool, "specs": specs, "metas": metas, "root_docs": root_docs,
            "day_info": day_info, "loc_raw": loc_raw}


def generate(cfg: dict[str, Any], seed: int, out: Path, workers: int | None = None, resume: bool = False,
             only: list[str] | None = None, grid2op_data: str | None = None) -> int:
    """Generate (or, with `only`, partly generate) one day under `out/day_<seed>/`; returns a process exit code."""
    row, order = day_row(cfg, seed)
    ddir = S.day_dir(out, seed)
    if (ddir / "day.json").exists():
        raise SystemExit(f"{ddir / 'day.json'} exists; a finished day is never regenerated")
    M = domain_module(cfg)
    ctx = load_context(cfg, grid2op_data)
    if cfg["domain"] == "power" and row["chronic"] not in ctx.inventory:
        raise SystemExit(f"chronic {row['chronic']} not in the environment's chronic list")
    walls: dict[str, float] = {}
    stall = int(cfg["generation"]["pool_stall_seconds"])
    ddir.mkdir(parents=True, exist_ok=True)
    check_run_fingerprint(ddir, config_sha256=config_fingerprint(cfg, seed, read_locations(cfg)[1]))

    def work(spec: Any) -> dict[str, Any]:
        return M.run_replay(spec, ctx)

    day_info = {"seed": seed, "role": row["role"], "order": order,
                **({"chronic": row["chronic"], "env_index": ctx.inventory[row["chronic"]]} if "chronic" in row else {})}
    keep: dict[str, dict[str, Any]] = {}

    def sink1(res: dict[str, Any]) -> None:
        rid = res["replay_id"]
        meta = {"replay_id": rid, "day_seed": seed, "domain": cfg["domain"], "kind": rid, "root_id": None,
                "candidate_id": None, "action_meta": None, "outcome": res["outcome"], "step_log": res["step_log"],
                "run": res["run"], "recipe": {"day": day_info, "command": None}}
        S.write_replay(ddir, res["arrays"], meta)
        walls[rid] = res["run"]["wall_seconds"]; keep[rid] = res["arrays"]
        print(f"{time.strftime('%H:%M:%S')} {rid} {res['outcome']['class']} wall={walls[rid]:.1f}s", flush=True)

    todo = []
    for rid in ("baseline", "baseline_repeat"):
        if rid != "baseline" and not matches(rid, only):
            continue
        if resume and S.replay_done(ddir, rid):
            arrays, m = S.read_replay(ddir, rid)
            keep[rid], walls[rid] = arrays, float(m["run"]["wall_seconds"])
        else:
            todo.append(baseline_spec(M, cfg, row, ctx, rid))
    run_pool(work, todo, worker_count(workers, len(todo)), sink1, stall)
    base = keep["baseline"]
    base_stored, base_meta = S.read_replay(ddir, "baseline")
    check_run_fingerprint(ddir, baseline_sha256=arrays_fingerprint(base_stored))
    common = {"subset": cfg["subset"], "domain": cfg["domain"], "day": day_info, "provenance": ctx.provenance,
              "rules": {**ctx.rules, **({"parameters": ctx.params, "shipped_parameters": ctx.shipped_params,
                                         "overrides": ctx.overrides} if cfg["domain"] == "power" else {})}}
    if base_meta["outcome"]["class"] != "complete":
        S.write_json(ddir / "day.json", {**common, "status": "rejected_baseline", "baseline_outcome": base_meta["outcome"],
                                         "replay_wall_seconds": walls})
        print(f"day {seed} rejected: baseline {base_meta['outcome']}", flush=True)
        return 3
    if "baseline_repeat" in keep:
        bad = arrays_equal(base, keep["baseline_repeat"], M.STATE_KEYS + ("valid",))
        if bad:
            S.write_json(ddir / "day.json", {**common, "status": "rejected_baseline_nondeterministic", "differs": bad,
                                             "replay_wall_seconds": walls})
            print(f"day {seed} rejected: the two baselines differ on {bad}", flush=True)
            return 4

    des = design_day(cfg, ctx, M, row, order, base)
    ri, specs, metas = des["ri"], des["specs"], des["metas"]
    print(f"branch points {[(r['kind'], r['step']) for r in des['roots']]} pool={des['pool']} branches={len(specs)}",
          flush=True)
    specs = [s for s in specs if matches(s.replay_id, only)]

    def sink2(res: dict[str, Any]) -> None:
        rid = res["replay_id"]
        meta = dict(metas[rid])
        r = meta["root_step"]
        arr = res["arrays"]
        upto = arr["frame_t"] <= r
        b_rows = [ri["row"](int(f)) for f in arr["frame_t"][upto]]
        bad = arrays_equal(arr, base, M.STATE_KEYS + ("valid",), upto, b_rows)
        meta["prefix_equals_baseline"] = not bad
        outcome = dict(res["outcome"])
        if bad:
            outcome = {"class": "invalid", "failure_class": "i", "reason": "prefix_mismatch", "differs": bad,
                       "simulated": res["outcome"]}
        meta.update({"outcome": outcome, "step_log": res["step_log"], "run": res["run"]})
        S.write_replay(ddir, arr, meta)
        walls[rid] = res["run"]["wall_seconds"]
        print(f"{time.strftime('%H:%M:%S')} {rid} {outcome['class']}{'' if not bad else ' PREFIX MISMATCH'} "
              f"wall={walls[rid]:.1f}s", flush=True)

    done2 = {s.replay_id for s in specs if resume and S.replay_done(ddir, s.replay_id)}
    for rid in done2:
        walls[rid] = float(S.read_replay(ddir, rid)[1]["run"]["wall_seconds"])
    todo = [s for s in specs if s.replay_id not in done2]
    run_pool(work, todo, worker_count(workers, len(todo)), sink2, stall)
    counts: dict[str, int] = {}
    for s in specs:
        c = S.read_replay(ddir, s.replay_id)[1]["outcome"]["class"]
        counts[c] = counts.get(c, 0) + 1
    ids = ["baseline"] + (["baseline_repeat"] if "baseline_repeat" in keep else []) + [s.replay_id for s in specs]
    day_doc = {**common, "status": "complete", "baseline_id": "baseline", "roots": des["root_docs"],
               "replay_ids": ids, "network": network_doc(ctx), "location_pool": des["pool"],
               "location_file": {"path": cfg["locations"]["file"], "sha256": hashlib.sha256(des["loc_raw"]).hexdigest()},
               "time": cfg["time"], "outcome_counts": counts,
               "cardinality": {"replays": len(ids), "branches": len(specs)},
               "replay_wall_seconds": walls, "aggregate_replay_wall_hours": round(sum(walls.values()) / 3600, 4),
               "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if only:
        day_doc["partial"] = list(only)
    S.write_json(ddir / "day.json", day_doc)
    print(S.write_index(out), json.dumps(counts), flush=True)
    return 0
