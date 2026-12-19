"""Water subsets (WorldST-W40 on Net2, WorldST-W119 on Net3): one EPANET 2.2 simulation of a 224-bin day through WNTR
1.5.0 (the only module that imports wntr).

A day's demand multiplier is an AR(1) temporal factor times a graph-smoothed spatial field, drawn from the day seed;
it multiplies the positive-demand junctions on Net2 and every junction on Net3. Hydraulics are pressure-driven. A
pipe closure is a WNTR time control at the event's time (`LinkStatus.Closed` / `Open`), one control per event, so
several pipes and staggered holds are allowed. Net3 keeps the controls it ships with: pump 10 on a time schedule,
pump 335 and bypass pipe 330 on tank 1's level. Pumps are links of the state but never actionable units; tanks and
reservoirs are source nodes of the incidence and of the connectivity check. Reports: frame f is the report at
(f - 1) x 900 s; a pipe closed at t reads flow exactly 0.0 and status 0 in the report at t.
"""
from __future__ import annotations

import math
import os
import platform
import re
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ..common import pins
from .network import UnitGraph, build_unit_graph
from .plan import events
from .power import sha256_file

ARRAY_KEYS = ("frame_t", "valid", "flow_lps", "link_status", "pressure_m", "demand_lps", "tank_level_m")
STATE_KEYS = ("flow_lps", "link_status", "pressure_m", "demand_lps", "tank_level_m")
BIN_SECONDS = 900
WNTR_VERSION = "1.5.0"
NET2_SCHEMA = {"nodes": 36, "junctions": 35, "tanks": 1, "reservoirs": 0, "links": 40, "pipes": 40, "pumps": 0,
               "valves": 0, "controls": 0, "positive_demand_junctions": 32}


def require_wntr(network_name: str):
    """WNTR at the pinned version and its shipped network file, checked against the pinned copy."""
    import wntr  # type: ignore[import-not-found]
    if wntr.__version__ != WNTR_VERSION:
        raise RuntimeError(f"the water subsets need WNTR {WNTR_VERSION}, found {wntr.__version__}")
    asset = Path(wntr.__file__).resolve().parent / "library" / "networks" / f"{network_name}.inp"
    if not asset.is_file() or sha256_file(asset) != pins()["wntr"][f"{network_name}.inp"]:
        raise RuntimeError(f"{asset} is missing or differs from the {network_name}.inp shipped with WNTR {WNTR_VERSION}")
    return wntr, asset


@dataclass(frozen=True)
class Topology:
    link_names: tuple[str, ...]
    junction_names: tuple[str, ...]
    demand_junction_names: tuple[str, ...]
    link_type: tuple[str, ...]
    link_length_m: np.ndarray
    link_diameter_m: np.ndarray
    link_roughness: np.ndarray
    junction_adjacency_with_self: np.ndarray


def _null_nan(x: np.ndarray) -> list[float | None]:
    """Static link feature as a JSON list: None where the link has none (a pump has no length, diameter or roughness)."""
    return [None if v != v else v for v in x.tolist()]


@lru_cache(maxsize=2)
def topology(network_name: str) -> Topology:
    """Link order, junctions, positive-demand junctions, static link features and the row-normalised junction
    adjacency (with self loops) that smooths the spatial demand field."""
    wntr, asset = require_wntr(network_name)
    wn = wntr.network.WaterNetworkModel(str(asset))
    links = tuple(str(name) for name in wn.link_name_list)
    junctions = tuple(str(name) for name in wn.junction_name_list)
    kinds, length, diameter, roughness = [], [], [], []
    for name in links:
        item = wn.get_link(name)
        kinds.append(type(item).__name__)
        length.append(float(getattr(item, "length", np.nan)))
        diameter.append(float(getattr(item, "diameter", np.nan)))
        roughness.append(float(getattr(item, "roughness", np.nan)))
    j_index = {name: i for i, name in enumerate(junctions)}
    j_adj = np.eye(len(junctions), dtype=np.float64)
    for _, item in wn.links():
        a, b = item.start_node_name, item.end_node_name
        if a in j_index and b in j_index:
            j_adj[j_index[a], j_index[b]] = 1.0
            j_adj[j_index[b], j_index[a]] = 1.0
    j_adj /= j_adj.sum(axis=1, keepdims=True)
    demand_junctions = tuple(name for name, node in wn.junctions()
                             if any(float(series.base_value) > 0.0 for series in node.demand_timeseries_list))
    if network_name == "Net2":
        schema = {"nodes": len(wn.node_name_list), "junctions": len(junctions), "tanks": len(wn.tank_name_list),
                  "reservoirs": len(wn.reservoir_name_list), "links": len(links), "pipes": len(wn.pipe_name_list),
                  "pumps": len(wn.pump_name_list), "valves": len(wn.valve_name_list),
                  "controls": len(wn.control_name_list), "positive_demand_junctions": len(demand_junctions)}
        if schema != NET2_SCHEMA:
            raise RuntimeError(f"Net2 differs from the expected structure: {schema}")
    return Topology(links, junctions, demand_junctions, tuple(kinds), np.asarray(length, dtype=np.float32),
                    np.asarray(diameter, dtype=np.float32), np.asarray(roughness, dtype=np.float32), j_adj)


@dataclass
class WaterContext:
    n_bins: int
    hydraulics: dict[str, Any]
    graph: UnitGraph
    node_names: list[str]
    node_types: list[str]
    junction_names: list[str]
    positive_junctions: list[str]
    tank_names: list[str]
    provenance: dict[str, Any] = field(default_factory=dict)
    network_name: str = "Net2"

    @property
    def rules(self) -> dict[str, Any]:
        return {"max_status_changed": None, "cooldown_steps": None}


def load_context(cfg: dict[str, Any]) -> WaterContext:
    net = str(cfg["source"]["network_name"])
    wntr, asset = require_wntr(net)
    topo = topology(net)
    wn = wntr.network.WaterNetworkModel(str(asset))
    nodes = [str(x) for x in wn.node_name_list]
    links = [str(x) for x in wn.link_name_list]
    idx = {n: i for i, n in enumerate(nodes)}
    ends = np.asarray([[idx[wn.get_link(l).start_node_name], idx[wn.get_link(l).end_node_name]] for l in links])
    types = [type(wn.get_node(n)).__name__ for n in nodes]
    sources = [i for i, n in enumerate(nodes) if types[i] in ("Tank", "Reservoir")
               or (types[i] == "Junction" and any(float(s.base_value) < 0 for s in wn.get_node(n).demand_timeseries_list))]
    demand = [idx[n] for n in topo.demand_junction_names]
    graph = build_unit_graph("water", links, nodes, ends, tuple(sources), tuple(demand),
                             static={"length_m": _null_nan(topo.link_length_m), "diameter_m": _null_nan(topo.link_diameter_m),
                                     "roughness": _null_nan(topo.link_roughness), "link_type": list(topo.link_type),
                                     "node_types": types})
    prov = {"network": f"{net}.inp", "wntr": wntr.__version__, "numpy": np.__version__,
            "python": platform.python_version()}
    return WaterContext(int(cfg["time"]["sim_bins"]), dict(cfg["hydraulics"]), graph, nodes, types,
                        list(topo.junction_names), list(topo.demand_junction_names), [str(t) for t in wn.tank_name_list],
                        prov, net)


def demand_multiplier(seed: int, topo: Topology, n_bins: int, *, rho: float = 0.95, temporal_std: float = 0.10,
                      spatial_std: float = 0.15, lower: float = 0.5, upper: float = 1.6,
                      network_name: str = "Net2") -> np.ndarray:
    """The day's demand multiplier with `n_bins` time bins: [positive-demand junction, time] for Net2 (spatial field
    centred and scaled over those junctions), [junction, time] for Net3."""
    rng = np.random.default_rng(int(seed))
    temporal = np.empty(n_bins, dtype=np.float64)
    temporal[0] = rng.normal(0.0, temporal_std)
    innovation_std = temporal_std * math.sqrt(1.0 - rho * rho)
    for t in range(1, n_bins):
        temporal[t] = rho * temporal[t - 1] + rng.normal(0.0, innovation_std)
    raw_spatial = rng.normal(0.0, 1.0, size=len(topo.junction_names))
    spatial_all = topo.junction_adjacency_with_self @ raw_spatial
    if network_name == "Net3":
        spatial = spatial_all - spatial_all.mean()
        scale = spatial.std()
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"degenerate spatial demand field for seed {seed}")
        spatial *= spatial_std / scale
        return np.clip(np.exp(spatial[:, None] + temporal[None, :]), lower, upper).astype(np.float32)
    junction_index = {name: i for i, name in enumerate(topo.junction_names)}
    positive_idx = np.asarray([junction_index[name] for name in topo.demand_junction_names], dtype=np.int64)
    spatial = spatial_all[positive_idx]
    spatial -= spatial.mean()
    scale = spatial.std()
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError(f"degenerate spatial demand field for seed {seed}")
    spatial *= spatial_std / scale
    return np.clip(np.exp(spatial[:, None] + temporal[None, :]), lower, upper).astype(np.float32)


def configured_network(multiplier: np.ndarray, n_bins: int, hyd: dict[str, Any], network_name: str = "Net2"):
    """The shipped network with `n_bins` 15-minute bins: hourly source patterns expanded to the 15-minute grid, the
    multiplier on positive-demand junctions (Net2) or on every junction (Net3), pressure-driven demand."""
    wntr, asset = require_wntr(network_name)
    topo = topology(network_name)
    multiplier = np.asarray(multiplier, dtype=np.float64)
    rows = topo.junction_names if network_name == "Net3" else topo.demand_junction_names
    if multiplier.shape != (len(rows), n_bins):
        raise ValueError(f"multiplier shape {multiplier.shape}")
    wn = wntr.network.WaterNetworkModel(str(asset))
    original: dict[tuple[str, int], np.ndarray] = {}
    for j_name, node in wn.junctions():
        for k, series in enumerate(node.demand_timeseries_list):
            pattern = series.pattern
            if pattern is None:
                factors = np.ones(n_bins, dtype=np.float64)
            else:
                values = np.asarray(pattern.multipliers, dtype=np.float64)
                factors = values[(np.arange(n_bins) // 4) % len(values)]
            original[(str(j_name), k)] = factors
    wn.options.time.duration = n_bins * BIN_SECONDS
    wn.options.time.hydraulic_timestep = BIN_SECONDS
    wn.options.time.report_timestep = BIN_SECONDS
    wn.options.time.pattern_timestep = BIN_SECONDS
    wn.options.time.rule_timestep = BIN_SECONDS
    wn.options.hydraulic.demand_model = hyd["demand_model"]
    wn.options.hydraulic.minimum_pressure = float(hyd["minimum_pressure_m"])
    wn.options.hydraulic.required_pressure = float(hyd["required_pressure_m"])
    wn.options.hydraulic.pressure_exponent = float(hyd["pressure_exponent"])
    positive_index = {name: i for i, name in enumerate(rows)}
    for j_name, node in wn.junctions():
        for k, series in enumerate(node.demand_timeseries_list):
            name = str(j_name)
            factors = original[(name, k)]
            if name in positive_index:
                factors = factors * multiplier[positive_index[name]]
            pattern_name = f"d6_{positive_index[name]}_{k}" if network_name == "Net3" else f"d8_{name}_{k}"
            wn.add_pattern(pattern_name, factors.tolist())
            series.pattern_name = pattern_name
    if hyd.get("source_valve_head_m") is not None:
        add_source_valves(wn, n_bins, float(hyd["source_valve_head_m"]))
    return wn


def source_valve_name(junction: str) -> str:
    return f"SRC_FCV_{junction}"


def add_source_valves(wn: Any, n_bins: int, head_m: float) -> list[str]:
    """Feed every inflow junction (a junction with negative demand; Net2: junction 1) from a reservoir at `head_m`
    through a check-valved pipe and a flow-control valve whose setting follows the junction's inflow schedule on every
    bin. Where the system can take the inflow, the valve delivers the scheduled inflow; where it cannot (a full tank,
    or the junction separated from the tank by closures), the junction's head is bounded by `head_m` and the valve
    delivers less. The junction's recorded demand is minus the valve flow, and its required demand minus the schedule."""
    from wntr.network import Control, ControlAction  # type: ignore[import-not-found]
    done = []
    for j_name, j in list(wn.junctions()):
        if not any(float(s.base_value) < 0 for s in j.demand_timeseries_list):
            continue
        q = np.zeros(n_bins)
        for s in j.demand_timeseries_list:
            pat = np.asarray(wn.get_pattern(s.pattern_name).multipliers, dtype=np.float64)
            q += -float(s.base_value) * pat[:n_bins]
            s.base_value = 0.0
        if np.any(q < 0):
            raise RuntimeError(f"junction {j_name}: inflow schedule has a negative bin")
        x, y = j.coordinates
        res, mid, valve = f"SRC_{j_name}", f"SRC_J_{j_name}", source_valve_name(str(j_name))
        wn.add_reservoir(res, base_head=head_m, coordinates=(x - 1.0, y))
        wn.add_junction(mid, base_demand=0.0, elevation=float(j.elevation), coordinates=(x - 0.5, y))
        wn.add_pipe(f"SRC_P_{j_name}", res, mid, length=1.0, diameter=1.0, roughness=140.0, minor_loss=0.0,
                    initial_status="OPEN", check_valve=True)
        wn.add_valve(valve, mid, str(j_name), diameter=1.0, valve_type="FCV", minor_loss=0.0,
                     initial_setting=float(q[0]), initial_status="Active")
        v = wn.get_link(valve)
        for t in range(1, n_bins):
            if q[t] != q[t - 1]:
                wn.add_control(f"{valve}_{t}", Control._time_control(
                    wn, int(t * BIN_SECONDS), "SIM_TIME", False, ControlAction(v, "setting", float(q[t]))))
        done.append(str(j_name))
        wn.worldst_source_inflow = {**getattr(wn, "worldst_source_inflow", {}), str(j_name): q}
    return done


@dataclass
class WaterSpec:
    replay_id: str
    day_seed: int
    record_from: int = 1                  # first stored frame (frame f = report at bin f - 1)
    record_to: int | None = None          # last stored frame (default: n_bins)
    command: np.ndarray | None = None
    root_step: int = 0                    # bin at which decision 1 acts
    spd: int = 2
    with_required: bool = False           # store the required demand (the day baseline)


def run_replay(spec: WaterSpec, ctx: WaterContext) -> dict[str, Any]:
    t0, started = time.perf_counter(), time.strftime("%Y-%m-%dT%H:%M:%S%z")
    n_bins = ctx.n_bins
    last = spec.record_to or n_bins
    if not 1 <= spec.record_from <= last <= n_bins:
        raise ValueError("record window outside the simulation")
    frames = np.arange(spec.record_from, last + 1, dtype=np.int64)
    bins_s = (frames - 1) * BIN_SECONDS
    links, nodes = ctx.graph.unit_names, ctx.node_names
    A: dict[str, np.ndarray] = {"frame_t": frames, "valid": np.zeros(len(frames), dtype=bool)}
    outcome: dict[str, Any]
    warn: list[str] = []
    try:
        topo = topology(ctx.network_name)
        mult = demand_multiplier(spec.day_seed, topo, n_bins, network_name=ctx.network_name)
        wn = configured_network(mult, n_bins, ctx.hydraulics, ctx.network_name)
        from wntr.network import Control, ControlAction, LinkStatus  # type: ignore[import-not-found]
        ev = events(spec.command, spec.root_step, spec.spd) if spec.command is not None else {}
        for step, lst in ev.items():
            if not 0 <= step < n_bins:
                raise ValueError(f"event at bin {step} outside the simulation")
            for u, v in lst:
                link = wn.get_link(links[u])
                act = ControlAction(link, "status", LinkStatus.Closed if v < 0 else LinkStatus.Open)
                wn.add_control(f"ts_{'close' if v < 0 else 'open'}_{links[u]}_{step}",
                               Control._time_control(wn, int(step * BIN_SECONDS), "SIM_TIME", False, act))
        from wntr.sim import EpanetSimulator  # type: ignore[import-not-found]
        with tempfile.TemporaryDirectory(prefix="worldst_water_") as tmp:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                res = EpanetSimulator(wn).run_sim(file_prefix=str(Path(tmp) / "net"), version=2.2,
                                                  convergence_error=True)
            warn = [str(c.message) for c in caught]
        q = res.link["flowrate"]
        times = np.asarray(q.index, dtype=np.int64)
        code = getattr(res, "error_code", None)
        if times.shape[0] < n_bins or not np.array_equal(times[:n_bins], np.arange(n_bins) * BIN_SECONDS):
            outcome = {"class": "terminated_unknown", "failure_class": "iii", "reason": "report_grid_short",
                       "n_reports": int(times.shape[0])} if code in (None, 0) else \
                {"class": "invalid", "failure_class": "i", "reason": f"epanet_error_code_{code}"}
        else:
            A["flow_lps"] = (q.loc[bins_s, links].to_numpy(np.float64) * 1000.0).astype(np.float32)
            A["link_status"] = res.link["status"].loc[bins_s, links].to_numpy(np.float64).astype(np.int8)
            A["pressure_m"] = res.node["pressure"].loc[bins_s, nodes].to_numpy(np.float64).astype(np.float32)
            A["demand_lps"] = (res.node["demand"].loc[bins_s, nodes].to_numpy(np.float64) * 1000.0).astype(np.float32)
            A["tank_level_m"] = res.node["pressure"].loc[bins_s, ctx.tank_names].to_numpy(np.float64).astype(np.float32)
            A["flow_m3s_f64"] = q.loc[bins_s, links].to_numpy(np.float64)          # exact values for the mass balance
            A["demand_m3s_f64"] = res.node["demand"].loc[bins_s, nodes].to_numpy(np.float64)
            for j in nodes:                                                       # inflow junctions: valve flow
                if source_valve_name(j) in q.columns:
                    qv = q.loc[bins_s, source_valve_name(j)].to_numpy(np.float64)
                    i = nodes.index(j)
                    A["demand_m3s_f64"] = A["demand_m3s_f64"].copy()
                    A["demand_m3s_f64"][:, i] = -qv
                    A["demand_lps"] = A["demand_lps"].copy()
                    A["demand_lps"][:, i] = (-qv * 1000.0).astype(np.float32)
            if spec.with_required:
                import wntr  # type: ignore[import-not-found]
                ed = wntr.metrics.expected_demand(wn)
                A["required_lps"] = (ed.loc[bins_s, ctx.junction_names].to_numpy(np.float64) * 1000.0).astype(np.float32)
                for j, qs in getattr(wn, "worldst_source_inflow", {}).items():   # an inflow junction: -schedule
                    A["required_lps"][:, ctx.junction_names.index(j)] = (-qs[frames - 1] * 1000.0).astype(np.float32)
            finite = all(np.isfinite(A[k]).all() for k in ("flow_lps", "pressure_m", "demand_lps"))
            if code not in (None, 0):
                outcome = {"class": "invalid", "failure_class": "i", "reason": f"epanet_error_code_{code}"}
            elif not finite:
                outcome = {"class": "invalid", "failure_class": "i", "reason": "nonfinite_output"}
            else:
                A["valid"][:] = True
                outcome = {"class": "complete", "failure_class": None, "reason": ""}
    except Exception as exc:  # EPANET error or WNTR convergence error: recorded, never a physical outcome
        msg = f"{type(exc).__name__}: {exc}"
        m = re.search(r"\b(\d{3})\b", str(exc))
        outcome = {"class": "invalid", "failure_class": "i",
                   "reason": f"epanet_error_{m.group(1)}" if m else "exception", "detail": msg[:2000]}
    if A["valid"].all() and len(frames):
        pos = [ctx.node_names.index(j) for j in ctx.positive_junctions]
        p = A["pressure_m"][:, pos]
        outcome["physical"] = {"min_demand_pressure_m": float(p.min()), "frames_below_required": int(np.sum(
            (p < float(ctx.hydraulics["required_pressure_m"])).any(axis=1))), "negative_pressure_entries": int(np.sum(p < 0))}
    for k in ARRAY_KEYS:
        if k not in A:
            shape = {"flow_lps": (len(frames), len(links)), "link_status": (len(frames), len(links)),
                     "pressure_m": (len(frames), len(nodes)), "demand_lps": (len(frames), len(nodes)),
                     "tank_level_m": (len(frames), len(ctx.tank_names))}[k]
            A[k] = np.full(shape, -1 if k == "link_status" else np.nan,
                           dtype=np.int8 if k == "link_status" else np.float32)
    return {"replay_id": spec.replay_id, "arrays": A, "outcome": outcome, "step_log": [{"warnings": warn[:50]}],
            "run": {"pid": os.getpid(), "started": started, "wall_seconds": time.perf_counter() - t0,
                    "n_bins": n_bins, "record_from": spec.record_from, "record_to": last}}


def step_clock(n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(day index, minute of day) of the time at which an action at bin s is applied (s x 900 s)."""
    t = np.arange(n_steps, dtype=np.int64) * BIN_SECONDS
    return t // 86400, (t % 86400) // 60
