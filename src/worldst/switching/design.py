"""Branch points (roots), the legal mask and the plan families of one root of the power and water subsets. Pure numpy;
deterministic given the day seed.

RNG stream per root: numpy.random.default_rng([day_seed, root_index, DESIGN_PURPOSE]) with purpose 51. Every draw is
made before simulation from the baseline and the static unit graph only; a candidate is
never redrawn because of a simulated outcome. Draws that break the static connectivity check are rejected and redrawn
(rejection sampling on the root stream); a designed member that cannot be drawn, or whose structure breaks the configured
operating rules (`plan.static_legality`, e.g. a restoration inside the Grid2Op line cooldown), is excluded before
simulation and recorded with its reason.

Families per root (WorldST-P59 and WorldST-W40 keep all of them at every root):
  duration   dur_d1, dur_d2, dur_d4, dur_d6        one unit u0 out from decision 1 for d decisions
  extent     ext_m2_d2, ext_m4_d2, ext_m8_d2       nested sets containing u0, d = 2
  grid       grid_0..2                             three off-cross (m, d) cells rotated across roots, as traffic
  R-loc      rank_0..5                             matched budget m = 2, d = 2: 3 random, 3 lowest-score rule (epsilon)
  R-sched    sched_0..5                            one pair {A, B}, d_S = 4 each, deadline decision 12, six schedules
  interaction ix_adj_sync, ix_adj_stag, ix_far_sync + one spatial singleton per held unit (6)
  singletons per held window of dur_d2, ext_m2_d2, ext_m4_d2, rank_0 (cap 8)
  repeat     one, of ext_m4_d2 (else rank_0, else dur_d2)

Per-root family rotation (WorldST-P186 and WorldST-W119): `rotation_keep` names the designed members a root keeps
(`design.root_rotation` of the config: members kept at every root plus one slot, slot index = (day order + root
index) mod the number of slots, as on WorldST-T196). `build_root(..., keep=...)` draws the full
design from the root's stream in the same order and then drops the members outside `keep` (an interaction member takes
its spatial singletons with it), before the temporal singletons and the repeat are derived from what is kept. With
keep=None nothing is dropped and the design is the unrotated one, draw for draw.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..traffic.design import grid_cells_for_root     # the rotation of the off-cross cells, shared with traffic

from .network import UnitGraph, keeps_connected
from .plan import make_command, runs, static_legality, summary

DESIGN_PURPOSE = 51
DURATIONS = (1, 2, 4, 6)
EXTENTS = (2, 4, 8)
RANK_SIZE = 6
RANK_M, RANK_D = 2, 2
SCHED_D = 4
SCHED_DEADLINE = 12
SCHEDULES = ((0, 4), (4, 0), (0, 0), (0, 2), (4, 8), (8, 8))   # (start of A, start of B) in decisions from the root
SINGLETON_SOURCES = ("dur_d2", "ext_m2_d2", "ext_m4_d2", "rank_0")
REPEAT_PRIORITY = ("ext_m4_d2", "rank_0", "dur_d2")
IX_SYNC = (0, 4)
IX_STAG = (2, 6)
IX_FAR_MIN_HOPS = 3
MAX_TRIES = 500


# ----------------------------------------------------------------------------------------------- roots


def candidate_roots(step_day: np.ndarray, step_minute: np.ndarray, day_index: int, start_hour: float,
                    end_hour: float, step_minutes: int, history_frames: int, future_steps: int,
                    last_frame: int, first_frame: int = 0) -> list[int]:
    """Native steps whose action time lies on day `day_index` (0-based) at start..end every `step_minutes`, with a full
    history (root - history + 1 >= first_frame) and the horizon inside the record (root + future <= last_frame)."""
    lo, hi = int(round(start_hour * 60)), int(round(end_hour * 60))
    ok = (np.asarray(step_day) == day_index) & (np.asarray(step_minute) >= lo) & (np.asarray(step_minute) <= hi) \
        & ((np.asarray(step_minute) - lo) % step_minutes == 0)
    steps = [int(s) for s in np.nonzero(ok)[0]]
    return [s for s in steps if s - history_frames + 1 >= first_frame and s + future_steps <= last_frame]


def select_roots(steps: Sequence[int], size: np.ndarray, stress: np.ndarray,
                 kinds: Sequence[str] = ("low", "mid", "high", "stress")) -> list[dict[str, Any]]:
    """Low / mid / high tercile of the system size (power: total load; water: total required demand), each the root
    closest to its tercile's median (ties to the earliest), and the most stressed root among the rest (power: highest max
    rho; water: lowest tank level, passed as its negative). Baseline only."""
    steps, size, stress = np.asarray(steps), np.asarray(size, float), np.asarray(stress, float)
    order = np.lexsort((steps, size))
    groups = np.array_split(order, 3)
    if any(len(g) == 0 for g in groups):
        raise ValueError("fewer than three candidate roots")
    chosen: dict[str, int] = {}
    for name, g in zip(("low", "mid", "high"), groups):
        med = float(np.median(size[g]))
        chosen[name] = int(min(g, key=lambda i: (abs(size[i] - med), steps[i])))
    rest = [i for i in range(len(steps)) if i not in chosen.values()]
    chosen["stress"] = int(min(rest, key=lambda i: (-stress[i], steps[i])))
    return [{"kind": k, "step": int(steps[chosen[k]]), "size": float(size[chosen[k]]),
             "stress": float(stress[chosen[k]])} for k in kinds]


def pool_units(role: str, pools: dict[str, Sequence[str]], locations: Sequence[dict[str, Any]],
               unit_names: Sequence[str]) -> list[int]:
    """Unit indices a day of this role may act on (location split keyed by unit index; train days: train locations
    only). A location that also names its unit must name the unit at that index."""
    for loc in locations:
        if loc.get("unit") is not None and str(unit_names[int(loc["unit_index"])]) != str(loc["unit"]):
            raise ValueError(f"location {loc} does not match unit {unit_names[int(loc['unit_index'])]}")
    pool = sorted(int(loc["unit_index"]) for loc in locations if loc["split"] in pools[role])
    if not pool:
        raise ValueError(f"empty location pool for role {role}")
    return pool


# ---------------------------------------------------------------------------------------- legal mask


def legal_mask(pool: Sequence[int], window: slice, status: np.ndarray, cooldown: np.ndarray | None = None,
               next_maint: np.ndarray | None = None, dur_maint: np.ndarray | None = None,
               root_frame: int | None = None, horizon_steps: int | None = None) -> tuple[list[int], dict[int, str]]:
    """Pool units that are in service over every baseline frame of `window` (root .. root + horizon), not in cooldown on
    any of them and (power) have no maintenance scheduled to start within the horizon."""
    legal, why = [], {}
    for u in pool:
        if not bool(np.all(status[window, u] > 0)):
            why[u] = "out_in_baseline"
        elif cooldown is not None and bool(np.any(cooldown[window, u] > 0)):
            why[u] = "cooldown"
        elif next_maint is not None and dur_maint is not None and int(dur_maint[root_frame, u]) > 0 \
                and 0 <= int(next_maint[root_frame, u]) <= int(horizon_steps):
            why[u] = "maintenance"
        else:
            legal.append(int(u))
    return legal, why


# ---------------------------------------------------------------------------------------- candidates


@dataclass
class Candidate:
    candidate_id: str
    group: str            # duration | extent | grid | rank | sched | interaction | singleton | spatial_singleton
    command: np.ndarray   # (windows, units) int8
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class RootDesign:
    candidates: list[Candidate]
    excluded: list[dict[str, Any]]           # designed members not simulated, with reason
    legal_units: list[int]
    illegal_units: dict[int, str]
    base_out: list[int]
    draws: dict[str, Any]                    # rejection counts and fallbacks


class _Drawer:
    def __init__(self, rng: np.random.Generator, g: UnitGraph, legal: list[int], base_out: Sequence[int]):
        self.rng, self.g, self.legal, self.base_out = rng, g, sorted(legal), list(base_out)
        self.rejections = 0

    def ok(self, units) -> bool:
        good = keeps_connected(self.g, set(units) | set(self.base_out))
        self.rejections += 0 if good else 1
        return good

    def subset(self, m: int, seen: set | None = None) -> list[int] | None:
        if len(self.legal) < m:
            return None
        for _ in range(MAX_TRIES):
            units = sorted(int(x) for x in self.rng.choice(self.legal, size=m, replace=False))
            if (seen is None or tuple(units) not in seen) and self.ok(units):
                return units
        return None


def _rule_pair(dr: _Drawer, score: np.ndarray, epsilon: float, seen: set) -> list[int] | None:
    """Lowest-score rule with perturbation: each slot takes the lowest-score legal unit not yet taken, skipping one more
    rank with probability epsilon each time (geometric). Ties by unit index."""
    ranked = sorted(dr.legal, key=lambda u: (float(score[u]), u))
    for _ in range(MAX_TRIES):
        left, pick = list(ranked), []
        for _slot in range(RANK_M):
            j = 0
            while j < len(left) - 1 and dr.rng.random() < epsilon:
                j += 1
            pick.append(left.pop(j))
        units = sorted(pick)
        if tuple(units) not in seen and dr.ok(units):
            return units
    return None


def _none_reason(dr: _Drawer, m: int) -> dict[str, str]:
    """Exclusion reason of a failed draw of m units: too few legal units, or MAX_TRIES draws without an admissible set."""
    return {"reason": "no_admissible_units" if len(dr.legal) < m else "draw_budget_exhausted"}


def _pairs(dr: _Drawer, kind: str) -> list[tuple[int, int]]:
    hops = dr.g.hops
    want = (lambda h: h == 1) if kind == "adjacent" else (lambda h: h >= IX_FAR_MIN_HOPS)
    return [(i, j) for i in dr.legal for j in dr.legal if i < j and want(int(hops[i, j]))
            and keeps_connected(dr.g, {i, j} | set(dr.base_out))]


def _draw_pair(dr: _Drawer, pairs: list[tuple[int, int]]) -> tuple[int, int]:
    i, j = pairs[int(dr.rng.integers(len(pairs)))]
    return (i, j) if dr.rng.random() < 0.5 else (j, i)


def build_root(rng: np.random.Generator, g: UnitGraph, legal: list[int], illegal: dict[int, str],
               base_out: Sequence[int], score: np.ndarray, global_root_index: int, n_windows: int, spd: int,
               rules: dict[str, Any], cfg: dict[str, Any], root_id: str,
               keep: Sequence[str] | None = None) -> RootDesign:
    """Every designed member of one root, in a fixed draw order (module docstring). `rules`: max_status_changed and
    cooldown_steps (None for water); `cfg`: the configuration's `design` block; `keep`: the designed ids this root
    keeps under a family rotation (None = all)."""
    dr = _Drawer(rng, g, legal, base_out)
    n = g.n
    cands: list[Candidate] = []
    excluded: list[dict[str, Any]] = []
    draws: dict[str, Any] = {}

    def add(cid: str, group: str, holds: list[tuple[int, int, int]] | None, **attrs: Any) -> None:
        if holds is None:
            excluded.append({"candidate_id": cid, "group": group, "reason": attrs.pop("reason", "no_admissible_units"),
                             **attrs})
            return
        cands.append(Candidate(cid, group, make_command(n_windows, n, holds), attrs))

    # duration and extent: u0 then a nested connected set grown along one permutation of the legal units
    perm = [int(x) for x in rng.permutation(dr.legal)]
    nested: list[int] = []
    for u in perm:
        if len(nested) < max(EXTENTS) and dr.ok(nested + [u]):
            nested.append(u)
    u0 = nested[0] if nested else None
    for d in DURATIONS:
        add(f"dur_d{d}", "duration", None if u0 is None else [(u0, 0, d)])
    for m in EXTENTS:
        add(f"ext_m{m}_d2", "extent", [(u, 0, 2) for u in nested[:m]] if len(nested) >= m else None,
            **({} if len(nested) >= m else {"reason": f"connected_nested_set_of_{len(nested)}<{m}"}))
    # R-loc: matched budget
    seen: set = set()
    rank_id = f"{root_id}_rloc"
    for i in range(RANK_SIZE):
        units = dr.subset(RANK_M, seen) if i < RANK_SIZE // 2 else _rule_pair(dr, score, float(cfg["rule_epsilon"]), seen)
        if units is not None:
            seen.add(tuple(units))
        add(f"rank_{i}", "rank", None if units is None else [(u, 0, RANK_D) for u in units], rank_set_id=rank_id,
            rank_origin="random" if i < RANK_SIZE // 2 else cfg["rule_name"],
            **({} if units is not None else _none_reason(dr, RANK_M)))
    # grid fill: rotated off-cross cells
    for i, (m, d) in enumerate(grid_cells_for_root(global_root_index)):
        units = dr.subset(m)
        add(f"grid_{i}", "grid", None if units is None else [(u, 0, d) for u in units], grid_cell=[m, d],
            **({} if units is not None else _none_reason(dr, m)))
    # R-sched: one pair, adjacent on even global roots and distant on odd ones
    want = "adjacent" if global_root_index % 2 == 0 else "distant"
    pairs = _pairs(dr, want)
    kind = want
    if not pairs:
        kind = "distant" if want == "adjacent" else "adjacent"
        pairs = _pairs(dr, kind)
    draws["sched_pair"] = {"wanted": want, "used": kind if pairs else None, "n_pairs": len(pairs)}
    sched_id = f"{root_id}_rsched"
    if pairs:
        a, b = _draw_pair(dr, pairs)
        for i, (sa, sb) in enumerate(SCHEDULES):
            add(f"sched_{i}", "sched", [(a, sa, sa + SCHED_D), (b, sb, sb + SCHED_D)], sched_set_id=sched_id,
                schedule=[sa, sb], sched_pair=[a, b], sched_pair_kind=kind, deadline=SCHED_DEADLINE)
    else:
        for i, (sa, sb) in enumerate(SCHEDULES):
            add(f"sched_{i}", "sched", None, sched_set_id=sched_id, schedule=[sa, sb], reason="no_admissible_pair")
    # interaction family and spatial singletons
    hops = g.hops
    adj, far = _pairs(dr, "adjacent"), _pairs(dr, "distant")
    draws["ix_pairs"] = {"adjacent": len(adj), "distant": len(far)}
    ix: list[Candidate] = []
    if adj:
        a, b = _draw_pair(dr, adj)
        for kind_id, w_b in (("ix_adj_sync", IX_SYNC), ("ix_adj_stag", IX_STAG)):
            ix.append(Candidate(kind_id, "interaction", make_command(n_windows, n, [(a, *IX_SYNC), (b, *w_b)]),
                                {"ix_kind": kind_id, "ix_pair": [a, b], "ix_hops": int(hops[a, b]),
                                 "ix_windows": [list(IX_SYNC), list(w_b)]}))
    else:
        add("ix_adj_sync", "interaction", None, reason="no_admissible_adjacent_pair")
        add("ix_adj_stag", "interaction", None, reason="no_admissible_adjacent_pair")
    if far:
        c, d = _draw_pair(dr, far)
        ix.append(Candidate("ix_far_sync", "interaction", make_command(n_windows, n, [(c, *IX_SYNC), (d, *IX_SYNC)]),
                            {"ix_kind": "ix_far_sync", "ix_pair": [c, d], "ix_hops": int(hops[c, d]),
                             "ix_windows": [list(IX_SYNC), list(IX_SYNC)]}))
    else:
        add("ix_far_sync", "interaction", None, reason="no_admissible_distant_pair")
    cands += ix
    for c in ix:
        for unit in c.attrs["ix_pair"]:
            cmd = np.zeros_like(c.command)
            cmd[:, unit] = c.command[:, unit]
            cands.append(Candidate(f"{c.candidate_id}__u{unit}", "spatial_singleton", cmd,
                                   {**c.attrs, "source": c.candidate_id, "singleton_unit": int(unit)}))
    if keep is not None:          # family rotation: every draw above is made, then the root keeps its slot
        keep_set = set(keep)
        unknown = sorted(keep_set - set(designed_ids()))
        if unknown:
            raise ValueError(f"rotation keeps unknown members {unknown}")
        base_id = lambda cid: cid.split("__")[0]
        draws["rotation"] = {"kept": sorted(keep_set, key=designed_ids().index),
                             "dropped": sorted({base_id(c.candidate_id) for c in cands if base_id(c.candidate_id) not in keep_set}
                                               | {e["candidate_id"] for e in excluded if e["candidate_id"] not in keep_set},
                                               key=designed_ids().index)}
        cands = [c for c in cands if base_id(c.candidate_id) in keep_set]
        excluded = [e for e in excluded if e["candidate_id"] in keep_set]
    # temporal singletons
    by_id = {c.candidate_id: c for c in cands}
    singles: list[Candidate] = []
    for sid in SINGLETON_SOURCES:
        src = by_id.get(sid)
        if src is None:
            continue
        held = sorted({w for _, w0, w1 in runs(src.command) for w in range(w0, w1)})
        if summary(src.command, spd)["m"] > int(cfg["singletons_max_m"]):
            continue
        for w in held:
            cmd = np.zeros_like(src.command)
            cmd[w] = src.command[w]
            singles.append(Candidate(f"{sid}__s{w}", "singleton", cmd,
                                     {"source": sid, "singleton_window": int(w),
                                      **({"rank_set_id": src.attrs["rank_set_id"]} if "rank_set_id" in src.attrs else {})}))
    cands += singles[:int(cfg["singletons_cap"])]
    # static operating rules (Grid2Op cooldown and status-change limit); structural, so excluded, never redrawn
    kept: list[Candidate] = []
    for c in cands:
        reasons = static_legality(c.command, spd, rules.get("max_status_changed"), rules.get("cooldown_steps"))
        if reasons:
            excluded.append({"candidate_id": c.candidate_id, "group": c.group, "reason": ";".join(reasons)})
        else:
            kept.append(c)
    by_id = {c.candidate_id: c for c in kept}
    rep = next((by_id[r] for r in REPEAT_PRIORITY if r in by_id), None)
    if rep is not None:
        kept.append(Candidate(f"{rep.candidate_id}__repeat", rep.group, rep.command.copy(),
                              {**rep.attrs, "repeat_of": rep.candidate_id}))
    draws["connectivity_rejections"] = dr.rejections
    return RootDesign(kept, excluded, list(dr.legal), dict(illegal), list(base_out), draws)


def action_meta(c: Candidate, spd: int, horizons: Sequence[int]) -> dict[str, Any]:
    out = {"candidate_type": c.group, "H": list(horizons), **summary(c.command, spd)}
    out.update({k: v for k, v in c.attrs.items()})
    return out


def rotation_keep(rotation: dict[str, Any] | None, day_order: int, root_index: int) -> tuple[list[str] | None, dict | None]:
    """(designed ids kept, slot) of one root under `design.root_rotation` ({always: [...], slots: [{name, candidates}]});
    (None, None) without a rotation. Slot index = (day order + root index) mod the number of slots."""
    if not rotation:
        return None, None
    slots = rotation["slots"]
    i = (int(day_order) + int(root_index)) % len(slots)
    keep = set(rotation.get("always", [])) | set(slots[i].get("candidates", []))
    unknown = sorted(keep - set(designed_ids()))
    if unknown:
        raise ValueError(f"root_rotation names unknown members {unknown}")
    return sorted(keep, key=designed_ids().index), {**slots[i], "index": i}


def designed_ids() -> list[str]:
    return ([f"dur_d{d}" for d in DURATIONS] + [f"ext_m{m}_d2" for m in EXTENTS] + [f"grid_{i}" for i in range(3)]
            + [f"rank_{i}" for i in range(RANK_SIZE)] + [f"sched_{i}" for i in range(len(SCHEDULES))]
            + ["ix_adj_sync", "ix_adj_stag", "ix_far_sync"])
