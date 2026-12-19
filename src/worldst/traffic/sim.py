"""One CityFlow replay from t=0 in a fresh engine (the only traffic module that runs the simulator besides `interact`).

The phase of every intersection is written every second, then `next_step`; observations are read every
`observe_seconds`. The phase comes from a per-second plan or from a controller deciding each window, and the record
is cut to a window. CityFlow is imported lazily.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .controllers import build_controller
from .network import Network
from .plan import compile_plan, fixed_plan, window_phases  # noqa: F401

STATE_HASH_VERSION = "state_hash_v1"
STATE_HASH_NOROUTE = "state_hash_v2_noroute"   # snapshot-mode days: `route` left out (CityFlow reports the full route
                                               # after `load`, the remaining route otherwise; every other field equal)


@dataclass(frozen=True)
class Clock:
    cycle: tuple[int, ...]
    width: int
    decision_seconds: int = 30
    observe_seconds: int = 10


@dataclass
class ReplaySpec:
    replay_id: str
    engine_config: str
    total_steps: int
    clock: Clock
    command: np.ndarray | None = None          # (windows, nodes) from root_step; None = fixed time
    root_step: int = 0
    controller: dict[str, Any] | None = None   # {"kind","seed",...params}; decides each window from control_start
    control_start_step: int = 0
    record_from_step: int = 0                  # frames with end time > this are stored; multiple of observe
    log_from_step: int = 0                     # departure log and throughput counters start here
    hash_steps: tuple[int, ...] = field(default_factory=tuple)
    hash_version: str = STATE_HASH_VERSION     # STATE_HASH_NOROUTE for every replay of a snapshot-mode day


def read_departure(engine: Any, vid: str) -> str:
    """Route of a vehicle as reported by the engine (`get_vehicle_info`), stored as a string."""
    return str(engine.get_vehicle_info(vid)["route"])


def state_snapshot(engine: Any, last_applied: np.ndarray, version: str = STATE_HASH_VERSION) -> str:
    """state_hash_v1: sha256 over every vehicle's full `get_vehicle_info` dict (id, lane/drivable, distance on lane,
    speed, route and all other reported fields), vehicles sorted by id, plus the engine time and the signal phases
    last written by the wrapper. CityFlow has no signal-phase read-back, so the written phases stand in."""
    if version == STATE_HASH_NOROUTE:
        return _state_hash_noroute(engine, last_applied)
    h = hashlib.sha256()
    h.update(f"{STATE_HASH_VERSION}|t={engine.get_current_time()}\n".encode())
    for vid in sorted(engine.get_vehicles()):
        info = engine.get_vehicle_info(vid)
        h.update((vid + "|" + repr(sorted(info.items())) + "\n").encode())
    h.update(b"phases|" + np.asarray(last_applied, dtype=np.int8).tobytes())
    return h.hexdigest()


def _state_hash_noroute(engine: Any, last_applied: np.ndarray) -> str:
    """state_hash_v2_noroute: state_hash_v1 without each vehicle's `route` field (snapshot-mode days, where a restored
    engine reports the full route; `interact.Episode.fingerprint` leaves it out for the same reason). That the routes are
    followed identically is checked on outcomes by the per-root full-replay audit (`checks.snapshot_audit`)."""
    h = hashlib.sha256()
    h.update(f"{STATE_HASH_NOROUTE}|t={engine.get_current_time()}\n".encode())
    for vid in sorted(engine.get_vehicles()):
        info = {k: v for k, v in engine.get_vehicle_info(vid).items() if k != "route"}
        h.update((vid + "|" + repr(sorted(info.items())) + "\n").encode())
    h.update(b"phases|" + np.asarray(last_applied, dtype=np.int8).tobytes())
    return h.hexdigest()


def run_replay(spec: ReplaySpec, net: Network) -> dict[str, Any]:
    import cityflow  # type: ignore[import-not-found]

    clock, n = spec.clock, net.n
    dec, obs = clock.decision_seconds, clock.observe_seconds
    if spec.record_from_step % obs or spec.total_steps % obs:
        raise ValueError("record start and horizon must be multiples of the observation interval")
    plan = (compile_plan(spec.command, spec.root_step, spec.total_steps, clock.cycle, clock.width, dec)
            if spec.command is not None else fixed_plan(spec.total_steps, n, clock.cycle, clock.width))
    controller = build_controller(spec.controller, net) if spec.controller else None
    realised: list[np.ndarray] = []
    applied = np.zeros((spec.total_steps, n), dtype=np.int8)
    hash_set = set(spec.hash_steps)
    hashes: dict[int, str] = {}
    lanes = net.incoming
    frame_t: list[int] = []
    counts: list[np.ndarray] = []
    waits: list[np.ndarray] = []
    cost: dict[str, list[float]] = {k: [] for k in ("queue_incoming", "delay_proxy_vs", "network_waiting",
                                                    "vehicles_in_network", "entered_cum", "finished_cum")}
    seen: set[str] = set()
    dep_id: list[str] = []
    dep_entry: list[int] = []
    dep_route: list[str] = []
    initial_vehicles = 0
    entered = 0
    window: np.ndarray | None = None
    engine = cityflow.Engine(spec.engine_config, thread_num=1)
    # An engine phase read-back is used when the binding exposes one; otherwise the written command stands in.
    readback = getattr(engine, "get_tl_phase", None)
    observed = np.zeros_like(applied) if readback is not None else None
    pid, started, t0 = os.getpid(), time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.perf_counter()
    for step in range(spec.total_steps):
        if controller is not None and step >= spec.control_start_step and step % dec == 0:
            row = controller.decide(len(realised), step, engine.get_lane_vehicle_count())
            realised.append(np.asarray(row, dtype=np.int8))
            window = window_phases(row, step, clock.cycle, clock.width, dec)
        phases = window[step % dec] if (controller is not None and step >= spec.control_start_step) else plan[step]
        applied[step] = phases
        for i, node in enumerate(net.nodes):
            engine.set_tl_phase(node, int(phases[i]))
        engine.next_step()
        if readback is not None:
            observed[step] = [readback(node) for node in net.nodes]
        t = step + 1
        if t >= spec.log_from_step:
            ids = engine.get_vehicles()
            if t == spec.log_from_step:
                seen.update(ids)
                initial_vehicles = len(ids)
            else:
                for vid in ids:
                    if vid not in seen:
                        seen.add(vid)
                        dep_id.append(vid); dep_entry.append(t); dep_route.append(read_departure(engine, vid))
                        entered += 1
        if t in hash_set:
            hashes[t] = state_snapshot(engine, applied[step], spec.hash_version)
        if t % obs == 0 and t > spec.record_from_step:
            lc, lw = engine.get_lane_vehicle_count(), engine.get_lane_waiting_vehicle_count()
            c = np.asarray([[lc.get(l, 0) for l in ls] for ls in lanes], dtype=np.int16)
            w = np.asarray([[lw.get(l, 0) for l in ls] for ls in lanes], dtype=np.int16)
            vin = engine.get_vehicle_count()
            frame_t.append(t); counts.append(c); waits.append(w)
            cost["queue_incoming"].append(float(w.sum()))
            cost["delay_proxy_vs"].append(float(w.sum()) * obs)          # waiting vehicles x frame length
            cost["network_waiting"].append(float(sum(lw.values())))
            cost["vehicles_in_network"].append(float(vin))
            cost["entered_cum"].append(float(entered))
            cost["finished_cum"].append(float(initial_vehicles + entered - vin))
    wall = time.perf_counter() - t0
    del engine
    if controller is not None:
        command = np.stack(realised)
        plan = compile_plan(command, spec.control_start_step, spec.total_steps, clock.cycle, clock.width, dec)
    else:
        command = spec.command
    a = spec.record_from_step
    return {
        "replay_id": spec.replay_id, "frame_t": np.asarray(frame_t, dtype=np.int64),
        "lane_count": np.stack(counts), "lane_wait": np.stack(waits),
        "phase_plan_1s": plan[a:], "phase_written_1s": applied[a:],
        "phase_applied_1s": (observed if observed is not None else applied)[a:],
        "action_command": command if command is not None else np.zeros((0, n), dtype=np.int8),
        "hash_steps": np.asarray(sorted(hashes), dtype=np.int64), "hash_values": np.asarray([hashes[k] for k in sorted(hashes)]),
        "dep_id": np.asarray(dep_id, dtype=str), "dep_entry": np.asarray(dep_entry, dtype=np.int64),
        "dep_route": np.asarray(dep_route, dtype=str),
        "cost": {k: np.asarray(v, dtype=np.float32) for k, v in cost.items()},
        "run": {"pid": pid, "started": started, "wall_seconds": wall, "total_steps": spec.total_steps,
                "record_from_step": a, "log_from_step": spec.log_from_step,
                "initial_vehicles": initial_vehicles,
                "applied_source": "engine_readback" if readback is not None else "written_command"},
        "state_hash_version": spec.hash_version,
    }


# ------------------------------------------------------------------------------------------- snapshot mode


@dataclass
class RootTask:
    """Snapshot mode (`generation.branch_mode: snapshot`, WorldST-T196): the branches of one root. One prefix replay
    from t=0 to the root under the fixed cycle, a CityFlow snapshot at the root, then every branch restored from it.
    Every branch spec shares the root, record start, log start, hash steps and hash version, as the full-replay branch
    specs of `generate` do."""
    root_id: str
    branches: list[ReplaySpec]


def _advance(engine: Any, net: Network, step: int, phases: np.ndarray, applied: np.ndarray, observed: np.ndarray | None,
             readback: Any, st: dict[str, Any], a: int, lf: int, hash_set: set[int], obs: int, version: str) -> None:
    """One second, exactly as the loop body of `run_replay` (fixed command, no controller)."""
    applied[step] = phases
    for i, node in enumerate(net.nodes):
        engine.set_tl_phase(node, int(phases[i]))
    engine.next_step()
    if readback is not None:
        observed[step] = [readback(node) for node in net.nodes]
    t = step + 1
    if t >= lf:
        ids = engine.get_vehicles()
        if t == lf:
            st["seen"].update(ids)
            st["initial"] = len(ids)
        else:
            for vid in ids:
                if vid not in st["seen"]:
                    st["seen"].add(vid)
                    st["dep_id"].append(vid); st["dep_entry"].append(t); st["dep_route"].append(read_departure(engine, vid))
                    st["entered"] += 1
    if t in hash_set:
        st["hashes"][t] = state_snapshot(engine, applied[step], version)
    if t % obs == 0 and t > a:
        lc, lw = engine.get_lane_vehicle_count(), engine.get_lane_waiting_vehicle_count()
        c = np.asarray([[lc.get(l, 0) for l in ls] for ls in net.incoming], dtype=np.int16)
        w = np.asarray([[lw.get(l, 0) for l in ls] for ls in net.incoming], dtype=np.int16)
        vin = engine.get_vehicle_count()
        st["frame_t"].append(t); st["counts"].append(c); st["waits"].append(w)
        cost = st["cost"]
        cost["queue_incoming"].append(float(w.sum()))
        cost["delay_proxy_vs"].append(float(w.sum()) * obs)
        cost["network_waiting"].append(float(sum(lw.values())))
        cost["vehicles_in_network"].append(float(vin))
        cost["entered_cum"].append(float(st["entered"]))
        cost["finished_cum"].append(float(st["initial"] + st["entered"] - vin))


def _copy_state(st: dict[str, Any]) -> dict[str, Any]:
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in st.items()}
    out["seen"] = set(st["seen"])
    out["hashes"] = dict(st["hashes"])
    out["cost"] = {k: list(v) for k, v in st["cost"].items()}
    return out


def run_root_branches(task: RootTask, net: Network) -> list[dict[str, Any]]:
    """Snapshot mode: every branch of `task`, each returned in the record layout of `run_replay` (same arrays, rows and
    time ranges: frames from record_from_step, phase rows from record_from_step, departures from log_from_step, hashes
    at every listed step). The prefix part of every record (steps < root) comes from the one prefix replay; the rest
    from the branch's own continuation after `load`. `run.branch_mode` = "snapshot" and `run.prefix_wall_seconds` are
    the only mode-specific record fields besides the hash version (`STATE_HASH_NOROUTE`)."""
    import cityflow  # type: ignore[import-not-found]

    specs = task.branches
    s0 = specs[0]
    clock, n = s0.clock, net.n
    dec, obs = clock.decision_seconds, clock.observe_seconds
    root, a, lf, version = s0.root_step, s0.record_from_step, s0.log_from_step, s0.hash_version
    for sp in specs:
        same = (sp.root_step, sp.record_from_step, sp.log_from_step, tuple(sp.hash_steps), sp.hash_version,
                sp.engine_config) == (root, a, lf, tuple(s0.hash_steps), version, s0.engine_config)
        if not same or sp.command is None or sp.controller is not None or sp.total_steps <= root \
                or sp.total_steps % obs:
            raise ValueError(f"{sp.replay_id}: not a branch of root {task.root_id} in snapshot mode")
    if a % obs or not (a <= root and lf <= root):
        raise ValueError("record and log must start before the root, on the observation grid")
    hash_set = set(s0.hash_steps)
    pid, started, t0 = os.getpid(), time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.perf_counter()
    engine = cityflow.Engine(s0.engine_config, thread_num=1)
    readback = getattr(engine, "get_tl_phase", None)
    fixed = fixed_plan(root, n, clock.cycle, clock.width)
    pre_applied = np.zeros((root, n), dtype=np.int8)
    pre_observed = np.zeros_like(pre_applied) if readback is not None else None
    st: dict[str, Any] = {"frame_t": [], "counts": [], "waits": [], "seen": set(), "dep_id": [], "dep_entry": [],
                          "dep_route": [], "initial": 0, "entered": 0, "hashes": {},
                          "cost": {k: [] for k in ("queue_incoming", "delay_proxy_vs", "network_waiting",
                                                   "vehicles_in_network", "entered_cum", "finished_cum")}}
    for step in range(root):
        _advance(engine, net, step, fixed[step], pre_applied, pre_observed, readback, st, a, lf, hash_set, obs, version)
    prefix_wall = time.perf_counter() - t0
    snap = engine.snapshot()
    out = []
    for sp in specs:
        tb = time.perf_counter()
        engine.load(snap)
        b = _copy_state(st)
        plan = compile_plan(sp.command, root, sp.total_steps, clock.cycle, clock.width, dec)
        applied = np.zeros((sp.total_steps, n), dtype=np.int8)
        applied[:root] = pre_applied
        observed = None
        if readback is not None:
            observed = np.zeros_like(applied)
            observed[:root] = pre_observed
        for step in range(root, sp.total_steps):
            _advance(engine, net, step, plan[step], applied, observed, readback, b, a, lf, hash_set, obs, version)
        wall = time.perf_counter() - tb
        hs = sorted(b["hashes"])
        out.append({
            "replay_id": sp.replay_id, "frame_t": np.asarray(b["frame_t"], dtype=np.int64),
            "lane_count": np.stack(b["counts"]), "lane_wait": np.stack(b["waits"]),
            "phase_plan_1s": plan[a:], "phase_written_1s": applied[a:],
            "phase_applied_1s": (observed if observed is not None else applied)[a:],
            "action_command": sp.command,
            "hash_steps": np.asarray(hs, dtype=np.int64), "hash_values": np.asarray([b["hashes"][k] for k in hs]),
            "dep_id": np.asarray(b["dep_id"], dtype=str), "dep_entry": np.asarray(b["dep_entry"], dtype=np.int64),
            "dep_route": np.asarray(b["dep_route"], dtype=str),
            "cost": {k: np.asarray(v, dtype=np.float32) for k, v in b["cost"].items()},
            "run": {"pid": pid, "started": started, "wall_seconds": wall, "total_steps": sp.total_steps,
                    "record_from_step": a, "log_from_step": sp.log_from_step, "initial_vehicles": b["initial"],
                    "applied_source": "engine_readback" if readback is not None else "written_command",
                    "branch_mode": "snapshot", "prefix_wall_seconds": prefix_wall, "root_id": task.root_id},
            "state_hash_version": version,
        })
    del engine
    return out
