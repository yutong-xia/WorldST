"""Generate one traffic day (WorldST-T16, WorldST-T196): the day baseline and its repeat, the Record behaviour
trajectories, then the branches of the four branch points.

Wave 1: the baseline (fixed-time control over the whole horizon), its repeat and the behaviour controllers run
concurrently; the branch points are then chosen from the baseline only. Wave 2: every plan of every branch point, each
a replay from t = 0 (`branch_mode: full`) or restored from a CityFlow snapshot taken at the branch point
(`branch_mode: snapshot`; the per-root repeat then stays a full replay from t = 0 and audits the restore). Each worker
runs one replay. A stored replay is never overwritten.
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
from .assets import flow_entries, graph_of, scenario_paths
from .controllers import CONTROLLER_VERSION, behaviour_summary
from .demand import prepare_day
from .network import build_network
from .sim import STATE_HASH_NOROUTE, STATE_HASH_VERSION, Clock, ReplaySpec, RootTask, run_replay, run_root_branches
from .store import day_dir, read_replay, replay_done, write_day, write_index, write_replay


def day_role(cfg: dict[str, Any], seed: int) -> tuple[str, int]:
    """(role, order in the configuration's day list) of a day."""
    for i, row in enumerate(cfg["days"]):
        if int(row["seed"]) == seed:
            return row["role"], i
    raise SystemExit(f"day seed {seed} is not listed in the configuration")


def road_layout(cfg: dict[str, Any], assets: Path) -> dict[str, Any]:
    """Road layout, route pool, fixed cycle and clock of a traffic configuration."""
    scn, eng = cfg["scenario"], cfg["engine"]
    roadnet, flow = scenario_paths(scn, assets)
    nodes, adjacency, incoming = graph_of(roadnet, int(scn["node_count"]))
    net = build_network(roadnet, nodes, adjacency, incoming)
    cycle = tuple(int(v) for v in eng["cycle"])
    width = eng["cycle_width_seconds"]
    width = int(width) if isinstance(width, int) else tuple(int(v) for v in width)
    if 0 in cycle:
        from dataclasses import replace
        net = replace(net, phase0_in_cycle=True)
    t = cfg["time"]
    return {"roadnet": roadnet, "entries": flow_entries(flow, cfg["demand"]), "net": net, "cycle": cycle,
            "width": width, "clock": Clock(cycle, width, t["decision_seconds"], t["observe_seconds"])}


def candidate_times(cfg: dict[str, Any]) -> list[int]:
    t, rc = cfg["time"], cfg["time"]["root_candidates"]
    return D.candidate_root_steps(t["day_seconds"], t["root_day_index"], rc["start_hour"], rc["end_hour"],
                                  rc["step_minutes"])


def horizon_seconds(cfg: dict[str, Any], times: list[int]) -> int:
    return max(times) + cfg["time"]["decisions_per_branch"] * cfg["time"]["decision_seconds"]


def read_locations(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], bytes]:
    raw = config_path(cfg, cfg["locations"]["file"]).read_bytes()
    return json.loads(raw)["locations"], raw


def location_splitter(cfg: dict[str, Any], locations: list[dict[str, Any]], nodes: list[str]) -> Any:
    """Per-branch location record (`locations.record_split`): for each changed intersection its split label in the
    location file (`unlabeled` when the file does not list it) and whether training days may act on it; the branch
    class is `train_pool` (every changed intersection is actable on training days), `heldout` (none is) or `mixed`."""
    labels = {loc["node"]: loc["split"] for loc in locations}
    train_splits = set(cfg["locations"]["pools"]["train"])
    unlabeled = cfg["locations"].get("unlabeled_split")

    def split_of(changed: list[int]) -> dict[str, Any]:
        lab = [labels.get(nodes[i], "unlabeled") for i in changed]
        seen = [x in train_splits or (x == "unlabeled" and unlabeled in train_splits) for x in lab]
        cls = "train_pool" if all(seen) else ("heldout" if not any(seen) else "mixed")
        return {"labels": lab, "acted_in_train": seen, "class": cls if changed else None}
    return split_of


def heldout_quota(cfg: dict[str, Any], role: str, locations: list[dict[str, Any]], nodes: list[str],
                  pool: list[int]) -> dict[str, Any] | None:
    """`locations.heldout_quota` for a day of this role: {splits, pool (node indices), rank_members, duration_anchor};
    None when the key is absent or the role has no quota (training days)."""
    q = cfg["locations"].get("heldout_quota")
    if not q or role not in q.get("roles", {}):
        return None
    splits = list(q["roles"][role])
    held = [i for i, node in enumerate(nodes) if node in {l["node"] for l in locations if l["split"] in splits}]
    if not set(held) <= set(pool):
        raise SystemExit(f"location quota pool {held} is not inside the {role} day pool")
    return {"splits": splits, "pool": held, "rank_members": int(q["rank_members"]), "duration_anchor": True}


def root_rows(cfg: dict[str, Any], order: int, ridx: int, seed: int, step: int, rid_root: str, scores: np.ndarray,
              net: Any, cycle: Any, width: Any, pool: list[int], quota: dict[str, Any] | None) -> dict[str, Any]:
    """The replayed rows of one branch point as (candidate, kind) pairs, with its rotation slot, interaction family,
    spatial singletons, repeat target and quota members."""
    t, des = cfg["time"], cfg["design"]
    dec = t["decision_seconds"]
    g = order * cfg["roots"]["per_day"] + ridx
    rng = np.random.default_rng([seed, ridx, D.DESIGN_PURPOSE])
    held = (quota["pool"], quota["rank_members"]) if quota is not None else (None, 0)
    full = D.build_candidates(rng, pool, step, rid_root, scores, g, net.n, t["decisions_per_branch"],
                              cycle, width, dec, des["rule_epsilon"], *held)
    slot = D.rotation_slot(des.get("root_rotation"), order, ridx)
    cands = full if slot is None else [c for c in full if c.candidate_id in slot["keep"]]
    by_id = {c.candidate_id: c for c in cands}
    if slot is None:
        extra = D.singletons(full, des["singletons_cap"], des["singletons_max_m"])
    else:       # temporal singletons of the sources this branch point keeps, then the cap
        extra = [s for s in D.singletons(full, 10 ** 6, des["singletons_max_m"]) if s.source in by_id][:des["singletons_cap"]]
    # drawn from the same stream after every draw of the designed candidates, so those are unchanged
    ix = D.build_interaction(rng, pool, step, net.adjacency, net.movements, net.incoming, net.n,
                             t["decisions_per_branch"], cycle, width, dec,
                             des.get("ix_far_phase_rule", "nontrivial")) if des.get("interaction_family") else []
    if slot is not None and not slot.get("interaction", False):
        ix = []                 # drawn above (the last draws of the stream), not replayed at this branch point
    spatial = D.spatial_singletons(ix) if des.get("spatial_singletons") else []
    rep = by_id[slot.get("repeat", D.REPEAT_TARGET) if slot is not None else D.REPEAT_TARGET]
    rows = [(c, "candidate") for c in cands] + [(c, "candidate") for c in ix] + \
           [(c, "singleton") for c in extra] + [(c, "singleton") for c in spatial] + \
           [(D.Candidate(rep.candidate_id + "__repeat", rep.group, rep.command.copy(), rep.rank_set_id,
                         rep.rank_origin), "repeat")]
    quota_ids = {c.candidate_id for c in full if c.quota}
    quota_ids |= {c.candidate_id for c in extra if c.source in quota_ids}
    return {"slot": slot, "by_id": by_id, "ix": ix, "spatial": spatial, "rep": rep, "rows": rows,
            "quota_ids": quota_ids, "g": g}


def root_id_of(seed: int, idx: int, kind: str, step: int) -> str:
    return f"d{seed}_r{idx}_{kind}_{step}"


def build_meta(kind: str, seed: int, flow_sha: str, recipe: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"day_seed": seed, "kind": kind, "flow_sha256": flow_sha, "recipe": recipe, **extra}


def generate(cfg: dict[str, Any], seed: int, out: Path, assets: Path, workers: int | None = None,
             resume: bool = False, only: list[str] | None = None) -> int:
    """Generate (or, with `only`, partly generate) one day under `out/day_<seed>/`; returns a process exit code."""
    role, order = day_role(cfg, seed)
    snapshot = cfg.get("generation", {}).get("branch_mode", "full") == "snapshot"
    hv = STATE_HASH_NOROUTE if snapshot else STATE_HASH_VERSION
    ddir = day_dir(out, seed)
    if (ddir / "day.json").exists():
        raise SystemExit(f"{ddir / 'day.json'} exists; a finished day is never regenerated")
    t = cfg["time"]
    dec, obs = t["decision_seconds"], t["observe_seconds"]
    lay = road_layout(cfg, assets)
    net, clock, cycle, width = lay["net"], lay["clock"], lay["cycle"], lay["width"]
    engine_config, flow = prepare_day(cfg, lay["roadnet"], lay["entries"], out / "work", seed)
    print(f"flow vehicles={flow['n_vehicles']} engine_config={engine_config}", flush=True)
    times = candidate_times(cfg)
    horizon = horizon_seconds(cfg, times)
    hist = t["history_seconds"]
    offsets = cfg["hash"]["pre_root_offsets_seconds"]
    base_hashes = sorted({s for r in times for s in D.hash_steps_for_root(r, offsets, t["decisions_per_branch"], dec)})
    stall = int(cfg["generation"].get("pool_stall_seconds", 300))
    ddir.mkdir(parents=True, exist_ok=True)
    check_run_fingerprint(ddir, config_sha256=config_fingerprint(cfg, seed, read_locations(cfg)[1]))
    walls: dict[str, float] = {}
    ids: list[str] = []

    def work(spec: Any) -> Any:
        if isinstance(spec, RootTask):
            return run_root_branches(spec, net)
        return run_replay(spec, net)

    def sink(meta_of: dict[str, dict[str, Any]], keep: dict[str, dict[str, Any]] | None = None):
        def on_one(res: dict[str, Any]) -> None:
            rid = res["replay_id"]
            meta = write_replay(ddir, res, meta_of[rid])
            walls[rid] = res["run"]["wall_seconds"]; ids.append(rid)
            if keep is not None:
                keep[rid] = res
            print(f"{time.strftime('%H:%M:%S')} {rid} wall={res['run']['wall_seconds']:.0f}s "
                  f"plan==applied={meta['plan_equals_applied']}", flush=True)

        def on_done(res: Any) -> None:
            for r in (res if isinstance(res, list) else [res]):
                on_one(r)
        return on_done

    # ---- wave 1: day baseline, repeat, behaviour trajectories (the baseline always runs: it fixes the branch points)
    specs, metas = [], {}
    base_recipe = {"day_seed": seed, "root_step": None, "prefix_command": [], "control_start_step": None}
    for rid, kind in (("baseline", "baseline"), ("baseline_repeat", "baseline_repeat")):
        specs.append(ReplaySpec(rid, str(engine_config), horizon, clock, hash_steps=tuple(base_hashes), hash_version=hv))
        metas[rid] = build_meta(kind, seed, flow["sha256"], base_recipe, root_id=None, branch_point_id=None,
                                reference_id="baseline", action_meta={"divergence_decision": None},
                                probe_role={"repeat_of": "baseline"} if kind == "baseline_repeat" else None)
    for i, b in enumerate(cfg["behaviour"]):
        rid = f"behaviour_{b['id']}"
        ctl_seed = int(np.random.default_rng([seed, D.BEHAVIOUR_PURPOSE, i]).integers(2 ** 31))
        spec_ctl = {**{k: v for k, v in b.items() if k != "id"}, "seed": ctl_seed}
        specs.append(ReplaySpec(rid, str(engine_config), horizon, clock, controller=spec_ctl,
                                control_start_step=t["control_start_seconds"], hash_version=hv))
        metas[rid] = build_meta("behaviour", seed, flow["sha256"],
                                {**base_recipe, "control_start_step": t["control_start_seconds"]}, root_id=None,
                                branch_point_id=None, reference_id="baseline", action_meta={"divergence_decision": None},
                                probe_role=None, policy={"behavior_policy_id": b["id"],
                                                         "controller_version": CONTROLLER_VERSION, "params": spec_ctl})
    specs = [s for s in specs if s.replay_id == "baseline" or matches(s.replay_id, only)]
    base: dict[str, dict[str, Any]] = {}
    todo1 = []
    for s in specs:
        if resume and replay_done(ddir, s.replay_id):
            ids.append(s.replay_id)
            walls[s.replay_id] = float(read_replay(ddir, s.replay_id)[1]["run"]["wall_seconds"])
            if s.replay_id == "baseline":
                base["baseline"] = read_replay(ddir, "baseline")[0]
        else:
            todo1.append(s)
    run_pool(work, todo1, worker_count(workers, len(todo1)), sink(metas, base), stall)
    b = base["baseline"]
    check_run_fingerprint(ddir, baseline_sha256=arrays_fingerprint(read_replay(ddir, "baseline")[0]))
    for rid in [s.replay_id for s in specs if s.replay_id.startswith("behaviour_")]:
        arrays, m = read_replay(ddir, rid)
        m["policy"].update({**behaviour_summary(arrays["action_command"]),
                            "realised_cost_delay_proxy_vs": m["cost_totals"]["delay_proxy_vs"]})
        (ddir / "policies").mkdir(exist_ok=True)
        (ddir / "policies" / f"{rid}.json").write_text(json.dumps(m["policy"], indent=1) + "\n")

    # ---- branch points from the baseline only
    q, cv = [], []
    for r in times:
        idx = int(np.searchsorted(b["frame_t"], r)); assert b["frame_t"][idx] == r
        qq, cc = D.queue_stats(b["lane_wait"][idx]); q.append(qq); cv.append(cc)
    roots = D.select_roots(np.asarray(times), np.asarray(q), np.asarray(cv), cfg["roots"]["kinds"])
    locations, loc_raw = read_locations(cfg)
    pool = D.pool_nodes(role, cfg["locations"]["pools"], locations, net.nodes, cfg["locations"].get("unlabeled_split"))
    split_of = location_splitter(cfg, locations, net.nodes) if cfg["locations"].get("record_split") else None
    quota = heldout_quota(cfg, role, locations, net.nodes, pool)
    print(f"branch points {[(r['kind'], r['step']) for r in roots]} pool={pool}", flush=True)

    # ---- wave 2: branches
    specs, metas, probes_pairs, root_docs = [], {}, [], []
    probes_rep = [{"original": "baseline", "repeat": "baseline_repeat", "kind": "baseline"}]
    root_of: dict[str, str] = {}
    for ridx, root in enumerate(roots):
        step = root["step"]
        rid_root = root_id_of(seed, ridx, root["kind"], step)
        fi = int(np.searchsorted(b["frame_t"], step))
        scores = D.release_scores(b["lane_count"][fi], net.phase_to_lane)
        rr = root_rows(cfg, order, ridx, seed, step, rid_root, scores, net, cycle, width, pool, quota)
        slot, by_id, ix, spatial, rep = rr["slot"], rr["by_id"], rr["ix"], rr["spatial"], rr["rep"]
        hashes = tuple(D.hash_steps_for_root(step, offsets, t["decisions_per_branch"], dec))
        for c, kind in rr["rows"]:
            rid = f"{rid_root}__{c.candidate_id}"
            meta_am = D.action_meta(c, t["horizons_decisions"], step, cycle, width, dec)
            if split_of is not None:
                meta_am["location_split"] = {**split_of(meta_am["changed_nodes"]),
                                             "quota": c.candidate_id in rr["quota_ids"]}
            specs.append(ReplaySpec(rid, str(engine_config), step + t["decisions_per_branch"] * dec, clock,
                                    command=c.command, root_step=step, record_from_step=step - hist,
                                    log_from_step=step - hist, hash_steps=hashes, hash_version=hv))
            extra_meta = {}
            if snapshot:
                root_of[rid] = rid_root
                extra_meta = {"replay_mode": "full_replay_audit" if kind == "repeat" else "snapshot"}
            metas[rid] = build_meta(kind, seed, flow["sha256"],
                                    {"day_seed": seed, "flow_sha256": flow["sha256"], "root_step": step,
                                     "prefix_command": [], "action_command": c.command.tolist(),
                                     "control_start_step": None},
                                    root_id=rid_root, branch_point_id=rid_root, reference_id="baseline",
                                    action_meta=meta_am, candidate_id=c.candidate_id,
                                    probe_role={"repeat_of": f"{rid_root}__{rep.candidate_id}"} if kind == "repeat" else None,
                                    **extra_meta)
        probes_rep.append({"original": f"{rid_root}__{rep.candidate_id}", "repeat": f"{rid_root}__{rep.candidate_id}__repeat",
                           "kind": "nontrivial_multi_intersection"})
        if all(p in by_id for p in D.PREFIX_PAIR):
            probes_pairs.append({"a": f"{rid_root}__{D.PREFIX_PAIR[0]}", "b": f"{rid_root}__{D.PREFIX_PAIR[1]}",
                                 "diverge_decision": 2, "root_step": step})
        root_doc = {"root_id": rid_root, "root_index": ridx, "global_root_index": rr["g"], **root,
                    "history_pointer": {"replay_id": "baseline", "frame_t_end": step}}
        if slot is not None:
            root_doc["rotation_slot"] = {"index": slot["index"], "name": slot.get("name"), "keep": slot["keep"],
                                         "interaction": bool(slot.get("interaction", False)) and bool(ix),
                                         "repeat": rep.candidate_id}
        if ix:
            root_doc["interaction"] = [
                {"candidate_id": c.candidate_id, "replay_id": f"{rid_root}__{c.candidate_id}", "ix_kind": c.ix_kind,
                 "ix_pair": list(c.ix_pair), "ix_hops": c.ix_hops, "ix_windows": [list(w) for w in c.ix_windows],
                 "ix_phase_rule": list(c.ix_phase_rule),
                 "phases": [int(c.command[w[0], node]) for node, w in zip(c.ix_pair, c.ix_windows)],
                 "spatial_singletons": [f"{rid_root}__{s.candidate_id}" for s in spatial if s.source == c.candidate_id]}
                for c in ix]
        root_docs.append(root_doc)
    specs = [s for s in specs if matches(s.replay_id, only)]
    done2 = {s.replay_id for s in specs if resume and replay_done(ddir, s.replay_id)}
    todo2: list[Any] = [s for s in specs if s.replay_id not in done2]
    ids.extend(sorted(done2))
    for rid in done2:
        walls[rid] = float(read_replay(ddir, rid)[1]["run"]["wall_seconds"])
    if snapshot:        # one task per branch point for the restored branches; repeats stay full replays from t = 0
        tasks: list[Any] = [s for s in todo2 if metas[s.replay_id]["kind"] == "repeat"]
        for rd in root_docs:
            br = [s for s in todo2 if root_of.get(s.replay_id) == rd["root_id"] and metas[s.replay_id]["kind"] != "repeat"]
            if br:
                tasks.append(RootTask(rd["root_id"], br))
        todo2 = tasks
    run_pool(work, todo2, worker_count(workers, len(todo2)), sink(metas), stall)

    present = set(ids)
    probes = {"repeats": [p for p in probes_rep if {p["original"], p["repeat"]} <= present],
              "prefix_pairs": [p for p in probes_pairs if {p["a"], p["b"]} <= present]}
    day_doc = {"subset": cfg["subset"], "day_seed": seed, "role": role,
               "flow": {k: v for k, v in flow.items() if k != "file"}, "baseline_id": "baseline",
               "replay_ids": sorted(ids), "roots": root_docs,
               "clock": {"cycle": list(cycle), "width": width, "decision_seconds": dec, "observe_seconds": obs},
               "probes": probes, "expected": {k: len(v) for k, v in probes.items()},
               "location_pool": pool, "demand": {"scale": float(cfg["demand"]["scale"])},
               "branch_mode": "snapshot" if snapshot else "full",
               "network": {"nodes": list(net.nodes), "adjacency": np.asarray(net.adjacency).astype(int).tolist()},
               "replay_wall_seconds": walls, "aggregate_replay_wall_hours": round(sum(walls.values()) / 3600, 3),
               "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if only:
        day_doc["partial"] = list(only)
    if quota is not None:
        day_doc["heldout_quota"] = quota
    if snapshot:
        from .checks import snapshot_audit
        day_doc.update(state_hash_version=hv,
                       snapshot_audit=snapshot_audit(ddir, [p for p in probes["repeats"] if p["kind"] != "baseline"]))
        print(f"snapshot audit: {'PASS' if day_doc['snapshot_audit']['pass'] else 'FAIL'} "
              f"({day_doc['snapshot_audit']['n']} restored branches against full replays)", flush=True)
    if split_of is not None:
        day_doc["location_split_source"] = {"file": cfg["locations"]["file"],
                                            "sha256": hashlib.sha256(loc_raw).hexdigest(),
                                            "unlabeled_split": cfg["locations"].get("unlabeled_split"),
                                            "train_day_splits": list(cfg["locations"]["pools"]["train"])}
    write_day(ddir, day_doc)
    print(write_index(out))
    return 0
