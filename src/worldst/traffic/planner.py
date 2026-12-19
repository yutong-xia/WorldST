"""Candidate generator, controllers and the episode loop of the traffic Interact.

At every replanning decision the generator proposes K action commands of H = 16 windows from the current time,
independently of the model that will score them: the fixed-time plan A0; max-pressure holds (the current max-pressure
phase held for d windows at the m pool intersections where it gains most pressure over the fixed phase, then A0; m = 0
means every intersection); and random draws from the plan grammar (m intersections of the location pool, one phase each
that differs from the fixed cycle in every held window, held for d windows from now). The random draws use a stream
seeded by (episode seed, decision index), so every controller sees the same draws at the same decision. A scorer
returns one cost per candidate (predicted or simulated waiting vehicle-seconds over H windows); the planner executes the
first window of the cheapest (ties: lowest index, A0 first).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .controllers import max_pressure_row, pressure
from .design import nontrivial_phases
from .interact import Episode
from .network import Network
from .plan import FOLLOW_CYCLE, fixed_phase_at, fixed_phase_set

GRAMMAR_M = (1, 2, 4, 8)
GRAMMAR_D = (1, 2, 4, 6)
WAIT_FRAMES_SECONDS = 10


@dataclass(frozen=True)
class GeneratorSpec:
    k: int = 8
    horizon: int = 16
    mp_holds: tuple[tuple[int, int], ...] = ((0, 1), (0, 2), (4, 2), (2, 2))   # (m, d); m = 0: every intersection
    purpose: int = 7301                                          # stream tag, distinct from the dataset's design stream


def _hold(n: int, horizon: int, assign: Mapping[int, int], d: int) -> np.ndarray:
    cmd = np.full((horizon, n), FOLLOW_CYCLE, dtype=np.int8)
    for node, ph in assign.items():
        cmd[:d, node] = ph
    return cmd


def candidates(spec: GeneratorSpec, net: Network, pool: Sequence[int], step: int, lane_count: Mapping[str, int],
               episode_seed: int, decision: int, cycle: Sequence[int], width: Any, dec: int) -> tuple[np.ndarray, list[dict]]:
    """(K, H, N) commands from `step` and one descriptor per candidate."""
    n, h = net.n, spec.horizon
    out, desc = [np.full((h, n), FOLLOW_CYCLE, dtype=np.int8)], [{"source": "A0", "m": 0, "d": 0}]
    mp = max_pressure_row(net, lane_count)
    fixed = fixed_phase_at(step, cycle, width)
    gain = {i: pressure(net, i, int(mp[i]), lane_count) - pressure(net, i, fixed, lane_count)
            for i in pool if int(mp[i]) != fixed}
    ranked = [i for i, _ in sorted(gain.items(), key=lambda kv: (-kv[1], kv[0])) if gain[i] > 0]
    # The full action leaves an intersection on the cycle only where the cycle shows the max-pressure phase for the
    # whole first window; elsewhere it sets that phase, so its first window is the rule controller's.
    first = fixed_phase_set(step, step + dec, cycle, width)
    every = [i for i in range(n) if first != {int(mp[i])}]
    for m, d in spec.mp_holds:
        nodes = every if m == 0 else ranked[:m]
        out.append(_hold(n, h, {i: int(mp[i]) for i in nodes}, d))
        desc.append({"source": "max_pressure_all" if m == 0 else "max_pressure", "m": len(nodes), "d": d if nodes else 0})
    rng = np.random.default_rng([int(episode_seed), int(decision), spec.purpose])
    pool = list(pool)
    while len(out) < spec.k:
        m = int(rng.choice([x for x in GRAMMAR_M if x <= len(pool)]))
        d = int(rng.choice(GRAMMAR_D))
        nodes = [int(x) for x in rng.choice(pool, size=m, replace=False)]
        ok = nontrivial_phases(step, d, cycle, width, dec)
        out.append(_hold(n, h, {i: int(rng.choice(ok)) for i in nodes}, d))
        desc.append({"source": "grammar", "m": m, "d": d})
    return np.stack(out), desc


Scorer = Callable[[Episode, np.ndarray], np.ndarray]     # (episode, (K, H, N) commands) -> (K,) costs


def predictor_scorer(predictor: Any) -> Scorer:
    """Scores candidates by the waiting vehicle-seconds of a predictor's forecast over the candidates' H windows.

    `predictor.predict(history, plans)` receives the observed history {"lane_count", "lane_wait": (90, N, 12) int16,
    "phase": (90, N) int8, "frame_t": (90,) int64} and the plans (K, H, N) int8 (-1 follows the fixed cycle, 1..8 holds
    that phase for the 30 s window) and returns {"lane_wait": (K, 3H, N, 12)} (other keys are ignored): the waiting
    vehicles on every incoming lane at each 10 s frame after the current time."""
    def score(ep: Episode, cands: np.ndarray) -> np.ndarray:
        lanes, phase, t = ep.history()
        history = {"lane_count": lanes[..., :12], "lane_wait": lanes[..., 12:], "phase": phase, "frame_t": t}
        pred = predictor.predict(history, np.asarray(cands))
        wait = np.asarray(pred["lane_wait"], dtype=np.float64)[:, :3 * cands.shape[1]]
        return WAIT_FRAMES_SECONDS * wait.sum(axis=(1, 2, 3))
    return score


def simulator_scorer(windows: int = 16) -> Scorer:
    """Simulator lookahead: the true waiting vehicle-seconds of each candidate from the current state."""
    return lambda ep, cands: ep.snapshot_costs(cands, windows)


class FixedTime:
    name = "fixed_time"

    def decide(self, ep: Episode, ctx: dict[str, Any]) -> np.ndarray:
        return np.full(ep.net.n, FOLLOW_CYCLE, dtype=np.int8)


class MaxPressureRule:
    name = "max_pressure"

    def decide(self, ep: Episode, ctx: dict[str, Any]) -> np.ndarray:
        return max_pressure_row(ep.net, ep.lane_count())


class Planner:
    """Receding-horizon planner around a scorer. Replans every `replan` decisions; between replans it executes the
    next window of the last chosen candidate."""

    def __init__(self, name: str, scorer: Scorer, replan: int = 1):
        self.name, self.scorer, self.replan = name, scorer, int(replan)
        self.plan: np.ndarray | None = None
        self.offset = 0
        self.log: list[dict] = []

    def decide(self, ep: Episode, ctx: dict[str, Any]) -> np.ndarray:
        j = ep.decision
        if self.plan is None or j % self.replan == 0:
            cands, desc = ctx["candidates"](ep)
            costs = np.asarray(self.scorer(ep, cands), dtype=np.float64)
            if costs.shape != (len(cands),) or not np.isfinite(costs).all():
                raise ValueError(f"{self.name}: decision {j} needs {len(cands)} finite candidate costs, got shape "
                                 f"{costs.shape} with {int((~np.isfinite(costs)).sum())} non-finite value(s)")
            k = int(np.argmin(costs))
            self.plan, self.offset = cands[k], 0
            self.log.append({"decision": j, "chosen": k, "chosen_desc": desc[k], "costs": costs.tolist()})
        row = self.plan[self.offset]
        self.offset += 1
        return row


def run_episode(controller: Any, engine_config: str, net: Network, clock: Any, root_step: int, pool: Sequence[int],
                episode_seed: int, decisions: int = 32, spec: GeneratorSpec = GeneratorSpec()) -> dict[str, Any]:
    """One episode from a branch point: `decisions` 30 s decisions under `controller`; returns the waiting
    vehicle-seconds per decision, the executed rows and the planner log."""
    ep = Episode(engine_config, net, clock, root_step).reset()
    cache: dict[int, tuple] = {}

    def cands(e: Episode) -> tuple[np.ndarray, list[dict]]:
        if e.decision not in cache:
            cache[e.decision] = candidates(spec, net, pool, e.step, e.lane_count(), episode_seed, e.decision,
                                           clock.cycle, clock.width, clock.decision_seconds)
        return cache[e.decision]
    ctx = {"candidates": cands, "episode_seed": episode_seed}
    per_dec = []
    for _ in range(decisions):
        row = controller.decide(ep, ctx)
        before = len(ep.cost_frames)
        ep.act(row)
        per_dec.append(float(sum(ep.cost_frames[before:])))
    rec = {"controller": controller.name, "root_step": root_step, "decisions": decisions,
           "episode_cost": float(sum(per_dec)), "decision_cost": per_dec,
           "finished_after_root": ep.finished_after_root, "vehicles_in_network_at_end": ep.vehicles_end,
           "rows": [r.tolist() for r in ep.rows], "planner_log": getattr(controller, "log", []),
           "frame_t": list(ep.frame_t), "lanes": np.stack(ep.lanes)}
    ep.close()
    return rec
