"""Interact of the power and water subsets: maintenance scheduling of the two units of a branch point's scheduling set.

An episode starts at a branch point r of a day, after the day baseline. Each of the two units (A, B) is taken out for
D_S = 4 consecutive decisions, both outages end by decision 12, and the cost window is decisions 1-16 after r. A
schedule (s_A, s_B) gives the start decisions; legal starts are 0..8, with at most two units out together and every
outage keeping the system connected (power also respects line status, cooldown and announced maintenance as observed).
At decision k the controller chooses among the legal schedules consistent with what has already started; the units
whose start is k are taken out, and the day is simulated again under the executed outages, so the state at k + 1 is the
simulator's. A physical blackout ends the episode; an illegal command or a simulator failure is reported as a failure.
The record reports whether both outages started (`both_started`), for each unit the valid frames it was out of service
(`held_frames`, of `required_hold_frames` = D_S x frames per decision), whether that is the full duration
(`held_full_duration`) and whether it was back in service right after (`returned_to_service`), and
`physical_termination`.

A controller is any object with `choose(episode, k, candidates, history) -> index`; `PredictorPlanner` wraps a
predictor (`worldst.predictors`) and picks the schedule of lowest predicted cost over the remaining decisions.
"""
from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np

from ..common import config_path
from ..metrics import MetricConfig, power_cost, water_cost
from . import design as D
from .network import keeps_connected

D_S, DEADLINE, LATEST, DECISIONS, CAP = 4, 12, 8, 16, 2


class InvalidReplay(RuntimeError):
    """A simulated trajectory that is invalid (simulator failure or illegal command): a failure, never a cost."""


class World:
    """The simulator context of one power or water configuration, its location pools, and whole-day replays under a
    per-native-step command. Arrays are indexed by frame: power row f = frame f (frame 0 is the reset), water row
    f = frame f + 1 (frame f is the report at (f - 1) x 900 s)."""

    def __init__(self, cfg: dict[str, Any], metrics_cfg: MetricConfig, grid2op_data: str | None = None):
        from .generate import domain_module, load_context, read_locations
        self.cfg, self.mcfg, self.domain = cfg, metrics_cfg, cfg["domain"]
        self.M = domain_module(cfg)
        self.ctx = load_context(cfg, grid2op_data)
        self.g = self.ctx.graph
        self.n = self.g.n
        self.locations = read_locations(cfg)[0]
        self.spd = int(cfg["time"]["steps_per_decision"])

    def pool(self, role: str) -> list[int]:
        return D.pool_units(role, self.cfg["locations"]["pools"], self.locations, self.g.unit_names)

    def connected(self, out_units: Sequence[int]) -> bool:
        return keeps_connected(self.g, list(out_units))

    def row(self, frame: int) -> int:
        return frame if self.domain == "power" else frame - 1

    def replay(self, day: dict[str, Any], command: np.ndarray, required: bool = False) -> dict[str, Any]:
        """Whole-day replay under `command` (native steps, units; 1 = out). Power: steps 0..len-1 from the chronic start;
        water: every bin of the day."""
        command = np.asarray(command, dtype=np.int8)
        if self.domain == "power":
            spec = self.M.PowerSpec("env", self.ctx.inventory[day["chronic"]], int(command.shape[0]),
                                    command=command, root_step=0, spd=1)
        else:
            windows = np.asarray(command[::2], dtype=np.int8)
            if not np.array_equal(np.repeat(windows, 2, axis=0)[:command.shape[0]], command):
                raise ValueError("a water command changes only on decision boundaries (even native steps)")
            spec = self.M.WaterSpec("env", int(day["seed"]), record_from=1, record_to=self.ctx.n_bins,
                                    command=windows, root_step=0, spd=2, with_required=required)
        res = self.M.run_replay(spec, self.ctx)
        if res["outcome"]["class"] not in ("complete", "physical_termination"):
            raise InvalidReplay(str(res["outcome"]))
        return res

    def n_steps(self, base: dict[str, np.ndarray]) -> int:
        return len(base["frame_t"]) - 1 if self.domain == "power" else self.ctx.n_bins

    def history(self, arr: dict[str, np.ndarray], command: np.ndarray, r: int) -> dict[str, np.ndarray]:
        """The observed history of `history_frames` frames ending at frame r, and the commands that produced it."""
        h = int(self.cfg["time"]["history_frames"])
        rows = np.arange(self.row(r - h + 1), self.row(r) + 1)
        cmd = np.zeros((rows.size, self.n), dtype=np.int8)
        # frame f shows the command of native step f - 1
        steps = rows if self.domain == "water" else rows - 1
        ok = (steps >= 0) & (steps < command.shape[0])
        cmd[ok] = command[steps[ok]]
        keys = (("rho_pct", "line_status", "served_load_mw") if self.domain == "power" else ("flow_lps", "link_status"))
        return {**{k: np.asarray(arr[k])[rows] for k in keys}, "command": cmd, "frame_t": np.arange(r - h + 1, r + 1)}

    def predicted_cost(self, pred: dict[str, np.ndarray], frames: int) -> np.ndarray:
        """Cost of each candidate's predicted future over its first `frames` frames (power: energy-not-served relative
        to zero demand, which every candidate shares, plus overload; water: excess shear)."""
        if self.domain == "power":
            rho = np.asarray(pred["rho_pct"], dtype=np.float64)[:, :frames]
            served = np.asarray(pred["served_load_mw"], dtype=np.float64)[:, :frames]
            return power_cost(rho, served, np.zeros_like(served), self.g.static["sbar_mva"],
                              overload_weight=float(self.mcfg.overload_weight), frame_hours=float(self.mcfg.frame_hours))
        flow = np.asarray(pred["flow_lps"], dtype=np.float64)[:, :frames]
        st = self.g.static
        return water_cost(flow, st["diameter_m"], st["roughness"], self.mcfg.tau_cond_pa, self.mcfg.pipe_index)

    def true_cost(self, arr: dict[str, np.ndarray], base: dict[str, np.ndarray], r: int) -> float:
        """Task cost of a simulated day over decisions 1-16 after frame r."""
        f = np.arange(r + 1, r + DECISIONS * self.spd + 1)
        rows = [self.row(int(x)) for x in f]
        valid = np.asarray(arr["valid"])[rows]
        if self.domain == "power":
            return float(power_cost(arr["rho_pct"][rows], arr["served_load_mw"][rows], base["served_load_mw"][rows],
                                    self.g.static["sbar_mva"], valid, float(self.mcfg.overload_weight),
                                    float(self.mcfg.frame_hours)))
        if not valid.all():
            raise InvalidReplay("invalid water frame in the cost window")
        st = self.g.static
        return float(water_cost(arr["flow_lps"][rows], st["diameter_m"], st["roughness"], self.mcfg.tau_cond_pa,
                                self.mcfg.pipe_index))


class Episode:
    """One maintenance-scheduling episode at branch point `root` (a day.json root record) of `day` (a config day row),
    starting from the stored or simulated day baseline `base` (arrays of the baseline replay)."""

    def __init__(self, world: World, day: dict[str, Any], base: dict[str, np.ndarray], root: dict[str, Any],
                 pair: Sequence[int]):
        self.w, self.day, self.base, self.root = world, day, base, root
        self.r, self.pair = int(root["step"]), tuple(int(u) for u in pair)
        if len(set(self.pair)) != 2:
            raise ValueError("the scheduling pair must contain two different units")

    def command(self, starts: dict[int, int]) -> np.ndarray:
        cmd = np.zeros((self.w.n_steps(self.base), self.w.n), np.int8)
        for u, k in starts.items():
            a = self.r + self.w.spd * k
            cmd[a:a + D_S * self.w.spd, u] = 1
        return cmd

    def candidates(self, k: int, started: dict[int, int], arr: dict[str, np.ndarray]) -> list[tuple[int, int]]:
        """Legal completions consistent with what has started, from the current observation only."""
        w, out = self.w, []
        s_now = w.row(self.r + w.spd * k)
        # a started unit inside its own outage window is covered by `active` below (it returns after the window); one
        # whose window has ended but that is still shown out stays out of service through its observed status
        in_window = {u for u, a in started.items() if a <= k < a + D_S}
        status_key = "line_status" if w.domain == "power" else "link_status"
        observed_out = set(np.flatnonzero(arr[status_key][s_now] <= 0).tolist()) - in_window
        for ss in itertools.product(range(LATEST + 1), repeat=2):
            if any((ss[i] != started[u]) if u in started else (ss[i] < k) for i, u in enumerate(self.pair)):
                continue
            ok = True
            if w.domain == "power":
                for i, u in enumerate(self.pair):
                    if u in started:
                        continue
                    wait = w.spd * (ss[i] - k)
                    nm, dm = int(arr["next_maintenance"][s_now, u]), int(arr["duration_maintenance"][s_now, u])
                    if arr["line_status"][s_now, u] <= 0 or int(arr["cooldown_line"][s_now, u]) > wait \
                            or (dm > 0 and nm >= 0 and wait < nm + dm and nm <= wait + D_S * w.spd):
                        ok = False
                        break
            unrelated = observed_out
            if not ok:
                continue
            for j in range(k, DECISIONS):
                active = {u for u, start in zip(self.pair, ss) if start <= j < start + D_S}
                if len(active) > CAP or not w.connected(sorted(unrelated | active)):
                    ok = False
                    break
            if ok:
                out.append(ss)
        return out

    def plans(self, cands: list[tuple[int, int]], k: int) -> np.ndarray:
        """(K, F, units) per-frame commands of the candidates over the F future frames after decision k."""
        fut = DECISIONS * self.w.spd
        a = self.r + self.w.spd * k
        out = []
        for ss in cands:
            c = self.command(dict(zip(self.pair, ss)))[a:a + fut]
            out.append(np.pad(c, ((0, fut - len(c)), (0, 0))))
        return np.stack(out)

    def hold(self, arr: dict[str, np.ndarray], started: dict[int, int]) -> list[tuple[int, bool, bool]]:
        """Per unit of the pair: (valid frames in which it was out of service within its D_S decisions, whether that is
        all D_S x spd of them, whether the first frame after the outage shows it in service again). A unit that never
        started is (0, False, False)."""
        w, key = self.w, "line_status" if self.w.domain == "power" else "link_status"
        out = []
        for u in self.pair:
            if u not in started:
                out.append((0, False, False))
                continue
            a = w.row(self.r + w.spd * started[u] + 1)   # the row of the first frame that can show the outage
            rows = np.arange(a, a + D_S * w.spd)
            n = int(np.sum(np.asarray(arr["valid"])[rows] & (np.asarray(arr[key])[rows, u] <= 0)))
            back = a + D_S * w.spd
            ret = back < len(arr["valid"]) and bool(arr["valid"][back]) and bool(arr[key][back, u] > 0)
            out.append((n, n == D_S * w.spd, ret))
        return out

    def run(self, controller: Any) -> dict[str, Any]:
        w = self.w
        started: dict[int, int] = {}
        log, failure, blocked = [], None, False
        cmd = self.command(started)
        arr = self.base
        result = {"arrays": self.base, "outcome": {"class": "complete"}}
        for k in range(LATEST + 1):
            if len(started) == 2:
                break
            r = self.r + w.spd * k
            if not arr["valid"][w.row(r)]:
                break                       # an absorbing physical blackout
            cands = self.candidates(k, started, arr)
            if not cands:
                blocked = True              # a protection outage made the registered jobs impossible
                break
            try:
                idx = int(controller.choose(self, k, cands, w.history(arr, cmd, r)))
            except InvalidReplay as exc:
                failure = str(exc)
                break
            chosen = cands[idx]
            log.append({"decision": k, "schedule": list(chosen), "n_candidates": len(cands)})
            for u, s in zip(self.pair, chosen):
                if u not in started and s == k:
                    started[u] = k
            new = self.command(started)
            if not np.array_equal(new, cmd):
                try:
                    result = w.replay(self.day, new, required=False)
                except InvalidReplay as exc:
                    failure = str(exc)
                    break
                arr, cmd = result["arrays"], new
        outcome = hold = None
        if not failure:
            try:
                outcome = w.true_cost(arr, self.base, self.r)
            except InvalidReplay as exc:
                failure = str(exc)
            else:
                hold = self.hold(arr, started)
        return {"root_id": self.root["root_id"], "pair": list(self.pair),
                "schedule": [started.get(u) for u in self.pair], "both_started": len(started) == 2,
                "required_hold_frames": D_S * w.spd,
                "held_frames": hold and [h[0] for h in hold], "held_full_duration": hold and [h[1] for h in hold],
                "returned_to_service": hold and [h[2] for h in hold],
                "physical_termination": result["outcome"]["class"] == "physical_termination",
                "maintenance_blocked": blocked, "failure": failure, "cost": outcome, "log": log}


class FirstLegal:
    """Reference rule: the first legal schedule at every decision (starts as early as possible)."""
    name = "first_legal"

    def choose(self, ep: Episode, k: int, cands, history) -> int:
        return 0


class PredictorPlanner:
    """Scores each legal schedule by the predictor's forecast over the remaining decisions and picks the cheapest
    (ties: the first in lexicographic order)."""

    def __init__(self, predictor: Any, name: str = "predictor"):
        self.predictor, self.name = predictor, name

    def choose(self, ep: Episode, k: int, cands, history) -> int:
        plans = ep.plans(cands, k)
        pred = self.predictor.predict(history, plans)
        cost = ep.w.predicted_cost(pred, ep.w.spd * (DECISIONS - k))
        if not np.isfinite(cost).all():
            raise InvalidReplay("non-finite predicted cost")
        return int(np.argmin(cost))


def episode_inputs(world: World, day_dir, root_index: int) -> tuple[dict[str, Any], dict[str, np.ndarray], dict, list]:
    """(config day row, baseline arrays, root record, scheduling pair) of one stored day's branch point."""
    import json
    from pathlib import Path
    from .store import read_replay
    ddir = Path(day_dir)
    doc = json.loads((ddir / "day.json").read_text())
    seed = int(doc["day"]["seed"])
    day = next(r for r in world.cfg["days"] if int(r["seed"]) == seed)
    base = read_replay(ddir, "baseline")[0]
    root = doc["roots"][root_index]
    sched = next(iter(v for k, v in root["sets"].items() if k.endswith("_rsched")), None)
    if not sched:
        raise SystemExit(f"{root['root_id']} has no scheduling set")
    meta = read_replay(ddir, sched[0])[1]
    return day, base, root, list(meta["action_meta"]["sched_pair"])


def metric_config_for(cfg: dict[str, Any]) -> MetricConfig:
    name = cfg["subset"].split("-", 1)[1].lower()
    return MetricConfig.load(config_path(cfg, f"../metrics/worldst_{name}.yaml"))
