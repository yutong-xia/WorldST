"""Power subsets (WorldST-P59, WorldST-P186): one Grid2Op replay from the chronic start (the only module that imports
grid2op).

A replay opens a fresh environment with the configured simulator seed, selects the day's chronic (`set_id`), applies
the configured parameter overrides (`change_parameters` before the reset), resets, and calls `env.step` once per native
5-minute step with the command's `set_line_status` events (-1 out, +1 restore). Every state channel, the per-step
legality and protection flags and the outcome class are recorded.

Grid2Op facts the records rely on: the observation after `reset` is frame 0, and an action at native step s first shows
in frame s + 1; `info` carries `is_illegal`, `is_ambiguous`, `disc_lines` (-1 = not disconnected by protection) and
`exception`; a disconnected line reads rho = 0; cutting off a substation ends the episode with an isolated-bus error.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..common import config_path, pins
from .network import UnitGraph, build_unit_graph, islanded_nodes, keeps_connected
from .plan import events

ARRAY_KEYS = ("frame_t", "clock", "valid", "rho_pct", "line_status", "p_or_mw", "load_p_mw", "gen_p_mw",
              "served_load_mw", "timestep_overflow", "cooldown_line", "next_maintenance", "duration_maintenance",
              "step_illegal", "step_ambiguous", "step_tripped")
STATE_KEYS = ("rho_pct", "line_status", "p_or_mw", "load_p_mw", "gen_p_mw", "served_load_mw", "timestep_overflow",
              "cooldown_line")                         # compared bitwise for determinism and the shared prefix
PARAM_KEYS = ("MAX_LINE_STATUS_CHANGED", "MAX_SUB_CHANGED", "NB_TIMESTEP_COOLDOWN_LINE", "NB_TIMESTEP_COOLDOWN_SUB",
              "NB_TIMESTEP_RECONNECTION", "NB_TIMESTEP_OVERFLOW_ALLOWED", "HARD_OVERFLOW_THRESHOLD",
              "SOFT_OVERFLOW_THRESHOLD", "NO_OVERFLOW_DISCONNECTION", "ENV_DC", "IGNORE_MIN_UP_DOWN_TIME",
              "ALLOW_DISPATCH_GEN_SWITCH_OFF")
PHYSICAL_MARKERS = ("isolated", "islanded", "disconnectedload", "disconnectedgenerator", "disconnected load",
                    "disconnected generator", "isolatedelement", "islandedgrid")
BACKEND_SEP = "::"


# ------------------------------------------------------------------------------------------- environment


def make_env(handle: str, seed: int | None = None):
    """A Grid2Op environment from a handle "<name or path>" or "lightsim2grid::<name or path>", with the opponent
    disabled and the registered environment name kept."""
    import grid2op  # type: ignore[import-not-found]
    from grid2op.Opponent import BaseOpponent, NeverAttackBudget  # type: ignore[import-not-found]

    backend, name = (handle.split(BACKEND_SEP, 1) if BACKEND_SEP in handle else (None, handle))
    extra = {}
    if backend == "lightsim2grid":
        from lightsim2grid import LightSimBackend  # type: ignore[import-not-found]
        extra = {"backend": LightSimBackend()}
    elif backend is not None:
        raise ValueError(f"unknown Grid2Op backend {backend!r}")
    env = grid2op.make(str(name), **extra, _add_cls_nm_bk=False, opponent_class=BaseOpponent,
                       opponent_budget_class=NeverAttackBudget, opponent_init_budget=0.0, opponent_budget_per_ts=0.0)
    if seed is not None:
        env.seed(int(seed))
    return env


def chronic_inventory(env) -> dict[str, int]:
    """Chronic path relative to the environment directory -> environment index."""
    root = Path(env.get_path_env()).resolve()
    handler = env.chronics_handler
    for obj in (handler, getattr(handler, "real_data", None)):
        if obj is None:
            continue
        for attr in ("subpaths", "_order", "_paths"):
            value = getattr(obj, attr, None)
            if value is None:
                continue
            try:
                n = len(value)
            except TypeError:
                continue
            if n > 0:
                out = {}
                for index, raw in enumerate(value):
                    p = Path(str(raw))
                    try:
                        canonical = p.resolve().relative_to(root).as_posix()
                    except (ValueError, OSError):
                        canonical = p.as_posix()
                    out[canonical] = index
                if len(out) != n:
                    raise RuntimeError("chronic canonicalization produced duplicate relative paths")
                return out
    raise RuntimeError("cannot determine the Grid2Op chronic list for this version")


def opponent_disabled(env) -> bool:
    cls = getattr(env, "_opponent_class", None)
    name = getattr(cls, "__name__", "") if cls is not None else type(getattr(env, "_opponent", None)).__name__
    budget = getattr(env, "_opponent_budget_per_ts", None)
    return name in {"BaseOpponent", "NeverAttackBudget"} and (budget is None or float(budget) == 0.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class PowerContext:
    handle: str
    env_seed: int
    overrides: dict[str, Any]
    params: dict[str, Any]                 # effective parameters after the overrides
    shipped_params: dict[str, Any]
    graph: UnitGraph
    inventory: dict[str, int]              # chronic path -> environment index
    env_dir: Path
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def rules(self) -> dict[str, Any]:
        return {"max_status_changed": int(self.params["MAX_LINE_STATUS_CHANGED"]),
                "cooldown_steps": int(self.params["NB_TIMESTEP_COOLDOWN_LINE"])}


def _params(env) -> dict[str, Any]:
    p = env.parameters
    return {k: (v.item() if hasattr(v, "item") else v) for k in PARAM_KEYS for v in [getattr(p, k)]}


def _apply_params(env, overrides: dict[str, Any]) -> None:
    if not overrides:
        return
    p = env.parameters
    for k, v in overrides.items():
        if k not in PARAM_KEYS:
            raise ValueError(f"Grid2Op parameter {k} is not one the dataset may set")
        setattr(p, k, v)
    env.change_parameters(p)


def load_context(cfg: dict[str, Any], grid2op_data: str | None = None) -> PowerContext:
    """Open the configured environment once: geometry, chronic list, parameters and line statics. The environment is
    opened from `grid2op_data/<environment>` when given, else by name (Grid2Op downloads it on first use). Workers build
    their own environment per replay (`run_replay`)."""
    src = cfg["source"]
    name = src["environment"]
    handle = str(Path(grid2op_data).expanduser() / name) if grid2op_data else name
    backend_version = None
    if src.get("backend"):
        handle = f"{src['backend']}{BACKEND_SEP}{handle}"
        import lightsim2grid  # type: ignore[import-not-found]
        backend_version = lightsim2grid.__version__
        if backend_version != str(src["backend_version"]):
            raise SystemExit(f"lightsim2grid {backend_version}, configured {src['backend_version']}")
    env = make_env(handle, int(src["simulator_seed"]))
    try:
        got = (int(env.n_sub), int(env.n_line), int(env.n_gen), int(env.n_load))
        want = tuple(int(src[k]) for k in ("expected_n_sub", "expected_n_line", "expected_n_gen", "expected_n_load"))
        if got != want:
            raise SystemExit(f"Grid2Op environment dimensions {got}, expected {want}")
        if not opponent_disabled(env):
            raise SystemExit("the Grid2Op opponent is not disabled")
        env_dir = Path(env.get_path_env()).resolve()
        line_or = np.asarray(env.line_or_to_subid, dtype=np.int64)
        line_ex = np.asarray(env.line_ex_to_subid, dtype=np.int64)
        shipped = _params(env)
        _apply_params(env, cfg["grid2op_parameters"])
        env.reset()
        params = _params(env)
        inv = chronic_inventory(env)
        thermal_env = np.asarray(env.get_thermal_limit(), dtype=np.float64)
        names_line = [str(x) for x in env.name_line]
        names_sub = [str(x) for x in env.name_sub]
        backend = type(env.backend).__name__
        if src.get("backend") and not backend.startswith("LightSimBackend"):
            raise SystemExit(f"backend class {backend}, expected LightSimBackend")
    finally:
        env.close()
    for k, v in cfg["grid2op_parameters"].items():
        if params[k] != v:
            raise SystemExit(f"Grid2Op parameter {k}: requested {v}, effective {params[k]}")
    want_files = pins()["grid2op"][name]
    bad = sorted(f for f, digest in want_files.items() if sha256_file(env_dir / f) != digest)
    if bad:
        raise SystemExit(f"{env_dir}: files {bad} differ from the pinned {name} environment")
    st = json.loads(config_path(cfg, src["lines_file"]).read_text())
    thermal = np.asarray(st["thermal_limit_a"], dtype=np.float64)
    vnom = np.asarray(st["v_nom_kv"], dtype=np.float64)
    if thermal.shape != thermal_env.shape or not np.allclose(thermal, thermal_env, rtol=1e-6):
        raise SystemExit("the configured thermal limits differ from env.get_thermal_limit()")
    sbar = np.sqrt(3.0) * vnom * thermal / 1000.0          # MVA (kV x A / 1000)
    graph = build_unit_graph("power", names_line, names_sub, np.stack([line_or, line_ex], axis=1),
                             static={"thermal_limit_a": thermal.tolist(), "v_nom_kv": vnom.tolist(),
                                     "sbar_mva": sbar.tolist(), "x_pu": st.get("x_pu")})
    import grid2op  # type: ignore[import-not-found]
    try:
        import pandapower  # type: ignore[import-not-found]
        pp = pandapower.__version__
    except ImportError:
        pp = "unavailable"
    prov = {"environment": name, "grid2op": grid2op.__version__, "pandapower": pp, "backend": backend,
            **({"lightsim2grid": backend_version} if backend_version else {}),
            "numpy": np.__version__, "python": platform.python_version()}
    return PowerContext(handle, int(src["simulator_seed"]), dict(cfg["grid2op_parameters"]), params, shipped,
                        graph, inv, env_dir, prov)


# ------------------------------------------------------------------------------------------------ replay


@dataclass
class PowerSpec:
    replay_id: str
    env_index: int
    n_steps: int                         # env.step calls; frames 0..n_steps
    record_from: int = 0                 # first stored frame
    command: np.ndarray | None = None    # (windows, lines) int8
    root_step: int = 0
    spd: int = 3


def _clock(obs) -> list[int]:
    return [int(obs.year), int(obs.month), int(obs.day), int(obs.hour_of_day), int(obs.minute_of_hour)]


def classify(graph: UnitGraph, done_step: int | None, exceptions: list[str], raised: str | None,
             illegal_steps: list[int], ambiguous_steps: list[int], refused_steps: list[int],
             last_status: np.ndarray | None, out_at_done: set[int], completed: bool,
             refused_outage_steps: list[int] | None = None) -> dict[str, Any]:
    """Outcome of one replay. class: complete | physical_termination | invalid | terminated_unknown (unattributed);
    failure_class: None, 'ii' (physical), 'i' (implementation or illegal command), 'iii' (unattributed).

    `refused_steps`: steps whose command Grid2Op refused as illegal while every line it touched had already been
    disconnected by protection in this branch (its reconnection cooldown still running). That is a physical outcome
    (ii): the line stays out, and the branch keeps its place and cost in its set. Any other illegal step is (i).
    `refused_outage_steps` (a subset): refused commands that were all outages (-1); when every refused step is of
    that kind the reason is `outage_refused_line_already_tripped`, otherwise `restoration_refused_after_protection_trip`."""
    out = _classify(graph, done_step, exceptions, raised, illegal_steps, ambiguous_steps, last_status, out_at_done,
                    completed)
    if refused_steps:
        out["refused_after_protection_trip"] = list(refused_steps)
        if out["class"] == "complete":
            only_outages = set(refused_steps) <= set(refused_outage_steps or ())
            out.update({"failure_class": "ii", "reason": "outage_refused_line_already_tripped" if only_outages
                        else "restoration_refused_after_protection_trip"})
    return out


def _classify(graph: UnitGraph, done_step: int | None, exceptions: list[str], raised: str | None,
              illegal_steps: list[int], ambiguous_steps: list[int], last_status: np.ndarray | None,
              out_at_done: set[int], completed: bool) -> dict[str, Any]:
    if raised is not None:
        return {"class": "invalid", "failure_class": "i", "reason": "backend_exception", "detail": raised}
    if ambiguous_steps:
        return {"class": "invalid", "failure_class": "i", "reason": "ambiguous_action", "steps": ambiguous_steps}
    if illegal_steps:
        return {"class": "invalid", "failure_class": "i", "reason": "illegal_action", "steps": illegal_steps}
    if done_step is None:
        return {"class": "complete" if completed else "invalid", "failure_class": None if completed else "i",
                "reason": "" if completed else "stopped_before_horizon"}
    text = " ".join(exceptions).lower().replace("_", "")
    if any(m.replace("_", "") in text for m in PHYSICAL_MARKERS):
        return {"class": "physical_termination", "failure_class": "ii", "reason": "blackout_exception_names_island",
                "done_step": done_step, "exception": exceptions}
    if last_status is not None:
        out = {int(u) for u in np.nonzero(last_status <= 0)[0]} | set(out_at_done)
        if not keeps_connected(graph, out):
            return {"class": "physical_termination", "failure_class": "ii", "reason": "blackout_post_trip_island",
                    "done_step": done_step, "exception": exceptions, "islanded_nodes": islanded_nodes(graph, out)}
    if any("stopiteration" in e.lower() or "chronic" in e.lower() for e in exceptions):
        return {"class": "invalid", "failure_class": "i", "reason": "chronic_ended", "done_step": done_step,
                "exception": exceptions}
    return {"class": "terminated_unknown", "failure_class": "iii",
            "reason": "divergence_without_island" if "diverg" in text else "done_without_cause",
            "done_step": done_step, "exception": exceptions}


def run_replay(spec: PowerSpec, ctx: PowerContext) -> dict[str, Any]:
    t0, started = time.perf_counter(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    n_line = ctx.graph.n
    frames = spec.n_steps + 1
    if spec.record_from < 0 or spec.record_from >= frames:
        raise ValueError("record_from outside the replay")
    n_rec = frames - spec.record_from
    A: dict[str, np.ndarray] = {
        "frame_t": np.arange(spec.record_from, frames, dtype=np.int64),
        "clock": np.full((n_rec, 5), -1, dtype=np.int32), "valid": np.zeros(n_rec, dtype=bool),
        "rho_pct": np.full((n_rec, n_line), np.nan, dtype=np.float32),
        "line_status": np.full((n_rec, n_line), -1, dtype=np.int8),
        "p_or_mw": np.full((n_rec, n_line), np.nan, dtype=np.float32),
        "served_load_mw": np.zeros(n_rec, dtype=np.float32),
        "timestep_overflow": np.full((n_rec, n_line), -1, dtype=np.int16),
        "cooldown_line": np.full((n_rec, n_line), -1, dtype=np.int16),
        "next_maintenance": np.full((n_rec, n_line), -2, dtype=np.int32),
        "duration_maintenance": np.full((n_rec, n_line), -1, dtype=np.int32),
        "step_illegal": np.zeros(n_rec, dtype=bool), "step_ambiguous": np.zeros(n_rec, dtype=bool),
        "step_tripped": np.zeros((n_rec, n_line), dtype=bool)}
    ev = events(spec.command, spec.root_step, spec.spd) if spec.command is not None else {}
    env = make_env(ctx.handle, ctx.env_seed)
    loads = gens = None
    raised, done_step, exceptions = None, None, []
    illegal_steps, ambiguous_steps, refused_steps, refused_outage_steps, tripped = [], [], [], [], set()
    step_log: list[dict[str, Any]] = []
    last_status, out_at_done, completed = None, set(), False
    try:
        _apply_params(env, ctx.overrides)
        env.set_id(int(spec.env_index))
        obs = env.reset()
        params = _params(env)
        loads = np.full((n_rec, int(env.n_load)), np.nan, dtype=np.float32)
        gens = np.full((n_rec, int(env.n_gen)), np.nan, dtype=np.float32)

        def record(f: int, o) -> None:
            i = f - spec.record_from
            if i < 0:
                return
            A["clock"][i] = _clock(o); A["valid"][i] = True
            A["rho_pct"][i] = np.asarray(o.rho, dtype=np.float32) * 100.0
            A["line_status"][i] = np.asarray(o.line_status, dtype=np.int8)
            A["p_or_mw"][i] = o.p_or; loads[i] = o.load_p; gens[i] = o.gen_p
            A["served_load_mw"][i] = float(np.asarray(o.load_p, dtype=np.float64).sum())
            A["timestep_overflow"][i] = o.timestep_overflow
            A["cooldown_line"][i] = o.time_before_cooldown_line
            A["next_maintenance"][i] = o.time_next_maintenance
            A["duration_maintenance"][i] = o.duration_next_maintenance

        record(0, obs)
        for s in range(spec.n_steps):
            acts = ev.get(s, [])
            action = env.action_space({"set_line_status": [(int(u), int(v)) for u, v in acts]}) if acts \
                else env.action_space({})
            amb_pre = bool(action.is_ambiguous()[0])
            status_before = np.asarray(obs.line_status, dtype=np.int8)
            try:
                obs, _, done, info = env.step(action)
            except Exception as exc:  # recorded, never a physical outcome
                raised = f"{type(exc).__name__}: {exc}"
                break
            disc = np.asarray(info.get("disc_lines", np.full(n_line, -1))) >= 0
            exc_list = [f"{type(e).__name__}: {e}" for e in (info.get("exception") or [])]
            ill, amb = bool(info.get("is_illegal", False)), amb_pre or bool(info.get("is_ambiguous", False))
            if ill:
                targets = {int(u) for u, _ in acts}
                (refused_steps if targets and targets <= tripped else illegal_steps).append(s)
                if targets and targets <= tripped and all(v < 0 for _, v in acts):
                    refused_outage_steps.append(s)
            if amb:
                ambiguous_steps.append(s)
            if ill or amb or disc.any() or exc_list or done:
                step_log.append({"step": s, "actions": [list(a) for a in acts], "illegal": ill, "ambiguous": amb,
                                 "is_illegal_reco": bool(info.get("is_illegal_reco", False)),
                                 "tripped": [int(u) for u in np.nonzero(disc)[0]], "exception": exc_list,
                                 "done": bool(done)})
            i = s + 1 - spec.record_from
            if done:
                done_step, exceptions = s, exc_list
                out_at_done = {int(u) for u, v in acts if v < 0} | {int(u) for u in np.nonzero(disc)[0]}
                last_status = status_before.copy()
                for u, v in acts:
                    if v > 0:
                        last_status[int(u)] = 1
                if i >= 0:
                    A["step_illegal"][i], A["step_ambiguous"][i], A["step_tripped"][i] = ill, amb, disc
                break
            tripped |= {int(u) for u in np.nonzero(disc)[0]}
            record(s + 1, obs)
            if i >= 0:
                A["step_illegal"][i], A["step_ambiguous"][i], A["step_tripped"][i] = ill, amb, disc
        else:
            completed = True
    finally:
        env.close()
    A["load_p_mw"] = loads if loads is not None else np.zeros((n_rec, 0), dtype=np.float32)
    A["gen_p_mw"] = gens if gens is not None else np.zeros((n_rec, 0), dtype=np.float32)
    outcome = classify(ctx.graph, done_step, exceptions, raised, illegal_steps, ambiguous_steps, refused_steps,
                       last_status, out_at_done, completed, refused_outage_steps)
    valid = A["rho_pct"][A["valid"]]
    trips_end = sorted(out_at_done - {int(u) for u, v in ev.get(done_step, []) if v < 0}) if done_step is not None else []
    outcome["physical"] = {"protection_trips": sorted(tripped), "trips_at_termination": trips_end,
                           "overload_line_frames": int(np.sum(valid > 100.0)) if valid.size else 0,
                           "max_rho_pct": float(np.nanmax(valid)) if valid.size else None}
    return {"replay_id": spec.replay_id, "arrays": A, "outcome": outcome, "step_log": step_log,
            "run": {"pid": os.getpid(), "started": started, "wall_seconds": time.perf_counter() - t0,
                    "n_steps": spec.n_steps, "record_from": spec.record_from, "env_index": spec.env_index,
                    "parameters": params if loads is not None else None}}


def step_clock(clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(day index from the first frame's date, minute of day) per frame of a full-day record (the observation time of
    frame f is the time at which an action at native step f is applied)."""
    d0 = _dt.date(*[int(x) for x in clock[0, :3]])
    day = np.asarray([(_dt.date(*[int(x) for x in c[:3]]) - d0).days for c in clock], dtype=np.int64)
    minute = clock[:, 3].astype(np.int64) * 60 + clock[:, 4].astype(np.int64)
    return day, minute
