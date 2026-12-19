"""Record behaviour trajectories of the power and water subsets: one closed-loop run of a maintenance policy over the
second day.

At each decision of the control period the policy may start one outage. Every decision draws the same three numbers
from the policy's stream default_rng([day_seed, policy index, purpose]) (start?, duration, unit), whether or not its gate
is open, so a gate changes only which proposals are accepted. A proposal starts with probability 0.25, lasts 1, 2, 4 or
6 decisions, picks a legal unit of the day's location pool, and is accepted only while fewer than two units are out.
The gates: `random` always open; `security_aware` (power) maximum line loading below 80 %; `pressure_aware` (water)
minimum pressure at the positive-demand junctions at least 20 m; `low_demand` only in the configured hours of lowest
load or demand. The state a gate reads is the simulation under the outages started so far; the day is simulated again
after each start, so the stored trajectory is the closed-loop one.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .interact import World

POLICIES = {"power": ("no_action", "random", "security_aware", "low_demand"),
            "water": ("no_action", "random", "pressure_aware", "low_demand")}


def _power_legal(w: World, arr: dict[str, np.ndarray], s: int, u: int, steps: int, active: set[int]) -> bool:
    """Frame s only: in service, out of cooldown, no announced maintenance within the outage, stays connected."""
    if not arr["valid"][s] or arr["line_status"][s, u] <= 0 or arr["cooldown_line"][s, u] > 0:
        return False
    nm, dm = int(arr["next_maintenance"][s, u]), int(arr["duration_maintenance"][s, u])
    if dm > 0 and 0 <= nm <= steps:
        return False
    return w.connected(sorted(set(np.flatnonzero(arr["line_status"][s] <= 0)) | set(active) | {int(u)}))


def run_power(w: World, day: dict[str, Any], base: dict[str, np.ndarray], policy: str) -> dict[str, Any]:
    """One power source (WorldST-P59, -P186): the policy acts on the day-two decision grid of the baseline."""
    off = w.cfg["record"]
    n_steps, n = len(base["frame_t"]) - 1, w.n
    cmd = np.zeros((n_steps, n), np.int8)
    result = {"arrays": base, "outcome": {"class": "complete"}, "step_log": []}
    holds, log = [], []
    if policy == "no_action":
        return {**result, "command": cmd, "holds": holds, "log": log}
    from .power import step_clock
    rng = np.random.default_rng([int(day["seed"]), POLICIES["power"].index(policy), int(off["seed_purpose"])])
    pool = w.pool(day["role"])
    dd, _ = step_clock(base["clock"])
    rows = np.flatnonzero(dd == 1)
    low = {int(h) for h in off["low_demand_hours"]}
    for s in range(int(rows[0]), int(rows[-1]) + 1, w.spd):
        arr = result["arrays"]
        if not arr["valid"][s]:
            log.append({"step": s, "terminal": True})
            break
        draw, d, unit_draw = float(rng.random()), int(rng.choice([1, 2, 4, 6])), float(rng.random())
        gate = policy == "random" or (policy == "security_aware" and float(np.max(arr["rho_pct"][s])) < 80.0) \
            or (policy == "low_demand" and int(base["clock"][s, 3]) in low)
        active = set(np.flatnonzero(cmd[s] > 0))
        end = min(s + w.spd * d, len(cmd))
        restoring = set(np.flatnonzero(cmd[s - 1] > cmd[s])) if s else set()
        legal = [int(u) for u in pool if u not in active | restoring and _power_legal(w, arr, s, u, end - s, active)]
        u = legal[min(int(unit_draw * len(legal)), len(legal) - 1)] if legal else None
        accepted = draw < .25 and gate and len(active) < 2 and end > s and u is not None
        log.append({"step": s, "unit": u, "duration": d, "gate": bool(gate), "accepted": bool(accepted),
                    "n_legal": len(legal)})
        if accepted:
            cmd[s:end, u] = 1
            holds.append([u, s, end])
            old = result["arrays"]
            result = w.replay(day, cmd)
            for key in ("valid", "rho_pct", "line_status", "served_load_mw"):
                if not np.array_equal(old[key][:s + 1], result["arrays"][key][:s + 1], equal_nan=True):
                    raise RuntimeError(f"the outage changed the trajectory before step {s}: {key}")
    return {**result, "command": cmd, "holds": holds, "log": log}


def run_water(w: World, day: dict[str, Any], policy: str) -> dict[str, Any]:
    """One water source (WorldST-W40, -W119): decisions at the even native steps of `record.control_steps`."""
    off = w.cfg["record"]
    n_steps = w.ctx.n_bins

    def simulate(holds: list[tuple[int, int, int]], required: bool = False) -> dict[str, Any]:
        cmd = np.zeros((n_steps, w.n), np.int8)
        for u, a, b in holds:
            cmd[a:b, u] = 1
        return {**w.replay(day, cmd, required=required), "command": cmd}

    if policy == "no_action":
        res = simulate([], required=True)
        return {**res, "holds": [], "log": []}
    rng = np.random.default_rng([int(day["seed"]), POLICIES["water"].index(policy), int(off["seed_purpose"])])
    pool = w.pool(day["role"])
    p, durs, cap = float(off["start_probability"]), [int(d) for d in off["durations"]], int(off["max_out"])
    low = {int(h) for h in off["low_demand_hours"]}
    holds: list[tuple[int, int, int]] = []
    res = simulate(holds)
    log = []
    c = off["control_steps"]
    for s in range(int(c["first"]), int(c["last"]) + 1, w.spd):
        arr = res["arrays"]
        u_start, u_dur, u_unit = rng.random(), rng.random(), rng.random()
        out = [u for u, a, b in holds if a <= s < b]
        if policy == "random":
            gate = True
        elif policy == "pressure_aware":        # the last observed frame before the action is frame s (row s - 1)
            pos = [w.ctx.node_names.index(j) for j in w.ctx.positive_junctions]
            gate = bool(float(np.asarray(arr["pressure_m"][s - 1], np.float64)[pos].min()) >= float(off["pressure_threshold_m"]))
        else:
            gate = int((s * 900) % 86400) // 3600 in low
        entry = {"step": s, "gate": gate, "out": out, "started": None}
        if gate and len(out) < cap and u_start < p:
            d = durs[min(int(u_dur * len(durs)), len(durs) - 1)]
            observed_out = out
            if off.get("respect_observed_status", False):
                observed_out = sorted(set(out) | set(np.flatnonzero(arr["link_status"][s - 1] == 0).tolist()))
            cands = [u for u in pool if u not in observed_out and w.connected(observed_out + [u])]
            if cands:
                u = cands[min(int(u_unit * len(cands)), len(cands) - 1)]
                holds.append((u, s, s + w.spd * d))
                entry["started"] = [u, d]
                res = simulate(holds)
            else:
                entry["no_candidate"] = True
        log.append(entry)
    if res["outcome"]["class"] != "complete":
        raise RuntimeError(f"day {day['seed']} {policy}: {res['outcome']}")
    shown = res["command"].astype(bool)
    if np.any(shown & (res["arrays"]["link_status"] != 0)) or np.any(res["arrays"]["flow_lps"][shown] != 0.0):
        raise RuntimeError(f"day {day['seed']} {policy}: a commanded-out pipe reads open or carries flow")
    return {**res, "holds": [list(h) for h in holds], "log": log}


def run_source(w: World, day: dict[str, Any], base: dict[str, np.ndarray], policy: str) -> dict[str, Any]:
    if policy not in POLICIES[w.domain]:
        raise SystemExit(f"policy {policy} is not one of {POLICIES[w.domain]}")
    return run_power(w, day, base, policy) if w.domain == "power" else run_water(w, day, policy)
