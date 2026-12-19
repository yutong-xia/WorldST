"""Branch-point (root) selection and plan design of the traffic subsets. Pure numpy; deterministic given the seeds.

RNG streams: numpy.random.default_rng([day_seed, root_index, DESIGN_PURPOSE]) for the plans of a root and
[day_seed, BEHAVIOUR_PURPOSE, policy_index] for the behaviour controllers (the demand uses purposes 11, 12, 13, 31).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..common import hop_distances
from .plan import (FOLLOW_CYCLE, LEGAL_PHASES, extent_and_duration, fixed_phase_at, fixed_phase_set, first_divergence,
                   hamming_to_fixed, windows_aligned)

DESIGN_PURPOSE = 41
BEHAVIOUR_PURPOSE = 43
DURATIONS = (1, 2, 4, 6)
EXTENTS = (1, 2, 4, 8)
OFF_CROSS_CELLS = tuple((m, d) for m in (2, 4, 8) for d in (1, 4, 6))   # grid minus duration row and d=2 column
ROOT_KINDS = ("low", "mid", "high", "imbalance")
SINGLETON_SOURCES = ("dur_d2", "ext_m2_d2", "ext_m4_d2", "rank_0")
REPEAT_TARGET = "ext_m4_d2"
PREFIX_PAIR = ("dur_d2", "dur_d4")
IX_KINDS = ("ix_adj_sync", "ix_adj_stag", "ix_far_sync")
IX_SYNC_WINDOWS = (0, 4)                     # held windows [start, stop): decisions 1-4
IX_STAG_WINDOWS = (2, 6)                     # second intersection of ix_adj_stag: decisions 3-6
IX_FAR_MIN_HOPS = 3
SPATIAL_PER_IX = 2


# ----------------------------------------------------------------------------------------------- roots


def candidate_root_steps(day_seconds: int, day_index: int, start_hour: float, end_hour: float,
                         step_minutes: int) -> list[int]:
    """Absolute seconds of the candidate root times on day `day_index` (0-based: day 2 -> index 1)."""
    n = int(round((end_hour - start_hour) * 60 / step_minutes))
    return [day_seconds * day_index + int(round(start_hour * 3600)) + k * step_minutes * 60 for k in range(n + 1)]


def select_roots(times: np.ndarray, queue: np.ndarray, cv: np.ndarray,
                 kinds: Sequence[str] = ROOT_KINDS) -> list[dict[str, Any]]:
    """Low/mid/high tercile of total queue (the element closest to its tercile's median queue, ties to the
    earliest time) and the highest imbalance CV among the rest (ties to the earliest time). Baseline only."""
    times, queue, cv = np.asarray(times), np.asarray(queue, float), np.asarray(cv, float)
    order = np.lexsort((times, queue))
    groups = np.array_split(order, 3)
    if any(len(g) == 0 for g in groups):
        raise ValueError("fewer than three candidate times")
    chosen: dict[str, int] = {}
    for name, g in zip(("low", "mid", "high"), groups):
        med = float(np.median(queue[g]))
        chosen[name] = int(min(g, key=lambda i: (abs(queue[i] - med), times[i])))
    rest = [i for i in range(len(times)) if i not in chosen.values()]
    chosen["imbalance"] = int(min(rest, key=lambda i: (-cv[i], times[i])))
    return [{"kind": k, "step": int(times[chosen[k]]), "network_queue": float(queue[chosen[k]]),
             "imbalance_cv": float(cv[chosen[k]])} for k in kinds]


def queue_stats(lane_wait_at: np.ndarray) -> tuple[float, float]:
    """(total queue, CV of per-intersection queue) from waiting counts (nodes, lanes) at one time."""
    q = lane_wait_at.sum(axis=1).astype(float)
    return float(q.sum()), float(q.std() / q.mean()) if q.mean() > 0 else 0.0


def release_scores(lane_count_at: np.ndarray, phase_to_lane: np.ndarray) -> np.ndarray:
    """(nodes, 8): vehicles on the incoming lanes each phase releases (a queue-served rule score)."""
    return np.einsum("pnl,nl->np", phase_to_lane.astype(float), lane_count_at.astype(float))


def pool_nodes(role: str, pools: dict[str, Sequence[str]], locations: Sequence[dict[str, Any]],
               nodes: Sequence[str], unlabeled_split: str | None = None) -> list[int]:
    """Node indices a day of this role may act on: the location splits listed for the role (train days: train
    locations only). Nodes the location file does not list are never acted on, unless `unlabeled_split` assigns them
    a split."""
    allowed = {loc["node"] for loc in locations if loc["split"] in pools[role]}
    if unlabeled_split is not None and unlabeled_split in pools[role]:
        listed = {loc["node"] for loc in locations}
        allowed |= {node for node in nodes if node not in listed}
    pool = [i for i, node in enumerate(nodes) if node in allowed]
    if not pool:
        raise ValueError(f"empty location pool for role {role}")
    return pool


# ---------------------------------------------------------------------------------------- candidates


@dataclass
class Candidate:
    candidate_id: str
    group: str                 # duration | extent | rank | grid | singleton
    command: np.ndarray        # (windows, nodes) int8
    rank_set_id: str | None = None
    rank_origin: str | None = None    # random | queue_release_perturbed
    source: str | None = None         # singleton: parent candidate id
    singleton_window: int | None = None
    grid_cell: tuple[int, int] | None = None
    ix_kind: str | None = None        # interaction and spatial singleton: the family member
    ix_pair: tuple[int, int] | None = None
    ix_hops: int | None = None
    ix_windows: tuple[tuple[int, int], ...] | None = None
    ix_phase_rule: tuple[str, ...] | None = None
    singleton_node: int | None = None  # spatial singleton: the one intersection kept
    quota: bool = False                # drawn from the role's non-train locations only (`heldout` of build_candidates)


def _fixed_in(root_step: int, w0: int, w1: int, cycle: Sequence[int], width: Any, dec: int) -> set[int]:
    """Phases the fixed cycle shows in windows w0..w1-1. Aligned cycles (WorldST-T16): the phase at each window start;
    per-entry widths (WorldST-T196): every phase shown at any second of those windows."""
    if windows_aligned(width, dec):
        return {fixed_phase_at(root_step + w * dec, cycle, width) for w in range(w0, w1)}
    return fixed_phase_set(root_step + w0 * dec, root_step + w1 * dec, cycle, width)


def nontrivial_phases(root_step: int, windows: int, cycle: Sequence[int], width: Any, dec: int) -> list[int]:
    """Legal phases that differ from the fixed cycle in every one of the first `windows` windows."""
    fixed = _fixed_in(root_step, 0, windows, cycle, width, dec)
    return [p for p in LEGAL_PHASES if p not in fixed]


def make_command(n_windows: int, n_nodes: int, assign: dict[int, int], d: int) -> np.ndarray:
    cmd = np.full((n_windows, n_nodes), FOLLOW_CYCLE, dtype=np.int8)
    for node, phase in assign.items():
        cmd[:d, node] = phase
    return cmd


def grid_cells_for_root(global_root_index: int, per_root: int = 3) -> list[tuple[int, int]]:
    """Off-cross (m, d) cells for the root with this global index: rotated so 16 roots cover all 9 cells."""
    return [OFF_CROSS_CELLS[(per_root * global_root_index + i) % len(OFF_CROSS_CELLS)] for i in range(per_root)]


def build_candidates(rng: np.random.Generator, pool: Sequence[int], root_step: int, root_id: str,
                     scores: np.ndarray, global_root_index: int, n_nodes: int, n_windows: int,
                     cycle: Sequence[int], width: Any, dec: int, rule_epsilon: float,
                     heldout: Sequence[int] | None = None, heldout_rank_members: int = 0) -> list[Candidate]:
    """The 16 candidates of one root (4 duration, 3 extent, 6 ranking, 3 grid).

    Location quota (`locations.heldout_quota`, validation and test days of WorldST-T196; None otherwise): the
    duration-family anchor is drawn from `heldout` (the role's non-train locations), the extent chain continues from
    that anchor through the full pool, and ranking members 0..heldout_rank_members-1 draw both intersections from
    `heldout`; every other draw uses the full pool. All draws come from the same root stream `rng`, so the design
    stays a function of the day seed and root index."""
    pool = list(pool)
    if len(pool) < max(EXTENTS):
        raise ValueError(f"location pool of {len(pool)} nodes cannot host m={max(EXTENTS)}")
    ok = lambda d: nontrivial_phases(root_step, d, cycle, width, dec)
    out: list[Candidate] = []
    perm = [int(x) for x in rng.permutation(pool)]
    held: list[int] | None = None
    if heldout is not None:
        held = sorted(int(x) for x in heldout)
        if len(held) < 2 or not set(held) <= set(pool):
            raise ValueError(f"location quota pool {held} must hold >= 2 intersections of the day's pool")
        anchor = int(rng.choice(held))
        perm = [anchor] + [x for x in perm if x != anchor]
    node0 = perm[0]
    phase0 = int(rng.choice(ok(max(DURATIONS))))
    for d in DURATIONS:
        out.append(Candidate(f"dur_d{d}", "duration", make_command(n_windows, n_nodes, {node0: phase0}, d),
                             quota=held is not None))
    assign = {node0: phase0}
    for m in EXTENTS[1:]:
        for node in perm[len(assign):m]:
            assign[node] = int(rng.choice(ok(2)))
        out.append(Candidate(f"ext_m{m}_d2", "extent", make_command(n_windows, n_nodes, dict(assign), 2)))
    rank_id = f"{root_id}_rank"
    seen: set[tuple] = set()
    allowed = ok(2)
    for i in range(6):
        src = held if (held is not None and i < heldout_rank_members) else pool
        for _ in range(100):
            nodes = [int(x) for x in rng.choice(src, size=2, replace=False)]
            if i < 3:
                phases = [int(rng.choice(allowed)) for _ in nodes]
                origin = "random"
            else:
                phases = []
                for node in nodes:
                    top = sorted(allowed, key=lambda p: (-scores[node, p - 1], p))[:2]
                    phases.append(top[1] if rng.random() < rule_epsilon else top[0])
                origin = "queue_release_perturbed"
            key = (tuple(sorted(zip(nodes, phases))))
            if key not in seen:
                seen.add(key)
                break
        else:
            raise RuntimeError("could not draw distinct matched-budget members")
        out.append(Candidate(f"rank_{i}", "rank", make_command(n_windows, n_nodes, dict(zip(nodes, phases)), 2),
                             rank_set_id=rank_id, rank_origin=origin, quota=src is held))
    for i, (m, d) in enumerate(grid_cells_for_root(global_root_index)):
        nodes = [int(x) for x in rng.choice(pool, size=m, replace=False)]
        phases = {n: int(rng.choice(ok(d))) for n in nodes}
        out.append(Candidate(f"grid_{i}", "grid", make_command(n_windows, n_nodes, phases, d), grid_cell=(m, d)))
    return out


def singletons(candidates: Sequence[Candidate], cap: int = 8, max_m: int = 4) -> list[Candidate]:
    """Matched singletons for the interaction residual: for each source (fixed priority) one branch per held window
    that keeps only that window's actions. m <= max_m only; at most `cap` in total."""
    by_id = {c.candidate_id: c for c in candidates}
    out: list[Candidate] = []
    for sid in SINGLETON_SOURCES:
        src = by_id[sid]
        m, d, _ = extent_and_duration(src.command)
        if m > max_m:
            raise ValueError(f"{sid} has m={m} > {max_m}")
        for w in range(d):
            cmd = np.full_like(src.command, FOLLOW_CYCLE)
            cmd[w] = src.command[w]
            out.append(Candidate(f"{sid}__s{w}", "singleton", cmd, source=sid, singleton_window=w,
                                 rank_set_id=src.rank_set_id))
    return out[:cap]


# ------------------------------------------------------------------------------ interaction family


def road_of(lane: str) -> str:
    """Road id of a lane id `<road>_<lane index>` (the roadnet's lane naming, as in `network`)."""
    return lane.rsplit("_", 1)[0]


def feed_roads(movements: Sequence[Sequence[Sequence[tuple[str, str]]]], incoming: Sequence[Sequence[str]],
               a: int, b: int) -> set[str]:
    """Roads that leave intersection `a` (outgoing lanes of a's roadLinks) and enter intersection `b` (b's incoming
    lanes): the road joining a to b, empty when there is none."""
    out_a = {road_of(o) for phase in movements[a] for _, o in phase}
    return out_a & {road_of(lane) for lane in incoming[b]}


def toward_roads(movements: Sequence[Sequence[Sequence[tuple[str, str]]]], incoming: Sequence[Sequence[str]],
                 hops: np.ndarray, a: int, b: int) -> set[str]:
    """Roads leaving `a` to each neighbour on a shortest path from a to b (for adjacent a, b: the direct link)."""
    nxt = [j for j in range(hops.shape[0]) if hops[a, j] == 1 and hops[j, b] == hops[a, b] - 1]
    return set().union(*(feed_roads(movements, incoming, a, j) for j in nxt)) if nxt else set()


def blocking_phases(movements: Sequence[Sequence[Sequence[tuple[str, str]]]], roads: set[str], a: int) -> list[int]:
    """Legal phases at `a` that release the fewest lane movements onto `roads`, i.e. holding one of them stops (as far
    as the phase table allows; right turns may be released in every phase) the flow from a into those roads. Movements
    are the roadnet's per-phase `availableRoadLinks` -> laneLinks (`network.Network.movements`). Empty when
    `roads` is empty or every phase releases the same number (the roadnet does not single out a blocking phase)."""
    if not roads:
        return []
    served = {p: sum(road_of(o) in roads for _, o in movements[a][p]) for p in LEGAL_PHASES}
    lo, hi = min(served.values()), max(served.values())
    return [] if lo == hi else [p for p in LEGAL_PHASES if served[p] == lo]


def nontrivial_in(root_step: int, w0: int, w1: int, cycle: Sequence[int], width: Any, dec: int) -> list[int]:
    """Legal phases that differ from the fixed cycle in every window w0..w1-1 (`nontrivial_phases` for w0 = 0)."""
    fixed = _fixed_in(root_step, w0, w1, cycle, width, dec)
    return [p for p in LEGAL_PHASES if p not in fixed]


def _phase_options(blocking: Sequence[int], window: tuple[int, int], root_step: int, cycle: Sequence[int],
                   width: Any, dec: int) -> tuple[list[int], str]:
    ok = nontrivial_in(root_step, window[0], window[1], cycle, width, dec)
    pick = [p for p in blocking if p in ok]
    return (pick, "blocks_toward_partner") if pick else (ok, "nontrivial")


def _hold(n_windows: int, n_nodes: int, holds: Sequence[tuple[int, int, tuple[int, int]]]) -> np.ndarray:
    cmd = np.full((n_windows, n_nodes), FOLLOW_CYCLE, dtype=np.int8)
    for node, phase, (w0, w1) in holds:
        cmd[w0:w1, node] = phase
    return cmd


def build_interaction(rng: np.random.Generator, pool: Sequence[int], root_step: int, adjacency: np.ndarray,
                      movements: Sequence[Sequence[Sequence[tuple[str, str]]]], incoming: Sequence[Sequence[str]],
                      n_nodes: int, n_windows: int, cycle: Sequence[int], width: Any, dec: int,
                      far_phase_rule: str = "nontrivial") -> list[Candidate]:
    """The interaction family of one root, drawn from `rng` after `build_candidates` has made all its draws.

    ix_adj_sync: two pool intersections 1 hop apart and joined by a road link, both held in decisions 1-4;
    ix_adj_stag: the same pair and first hold, the second intersection held in decisions 3-6;
    ix_far_sync: two pool intersections at hop distance >= 3, both held in decisions 1-4.
    Held phase at each intersection: a phase that stops the flow from it into the road toward its partner
    (`blocking_phases` on `toward_roads`) and differs from the fixed cycle in every held window; when the roadnet
    defines no such phase, a non-trivial phase as in `build_candidates`. For the far pair the partner is not joined by a
    road, so the non-trivial rule applies unless `far_phase_rule` is "toward_partner" (first road on a shortest path).
    The pair order (which intersection is held first) is drawn uniformly."""
    if far_phase_rule not in ("nontrivial", "toward_partner"):
        raise ValueError(f"unknown far_phase_rule {far_phase_rule}")
    pool = sorted(int(x) for x in pool)
    hops = hop_distances(adjacency)
    adj = [(i, j) for i in pool for j in pool if i < j and hops[i, j] == 1
           and (feed_roads(movements, incoming, i, j) or feed_roads(movements, incoming, j, i))]
    far = [(i, j) for i in pool for j in pool if i < j and hops[i, j] >= IX_FAR_MIN_HOPS]
    if not adj or not far:
        raise ValueError(f"location pool {pool} has {len(adj)} adjacent and {len(far)} far pairs; both are needed")

    def draw_pair(pairs: list[tuple[int, int]]) -> tuple[int, int]:
        i, j = pairs[int(rng.integers(len(pairs)))]
        return (i, j) if rng.random() < 0.5 else (j, i)

    def blocking(x: int, y: int) -> list[int]:
        return blocking_phases(movements, toward_roads(movements, incoming, hops, x, y), x)

    opt = lambda blk, win: _phase_options(blk, win, root_step, cycle, width, dec)
    a, b = draw_pair(adj)
    blk_a, blk_b = blocking(a, b), blocking(b, a)
    opts_a, rule_a = opt(blk_a, IX_SYNC_WINDOWS)
    pa = int(rng.choice(opts_a))
    opts_b, rule_b = opt(blk_b, IX_SYNC_WINDOWS)
    pb = int(rng.choice(opts_b))
    opts_b2, rule_b2 = opt(blk_b, IX_STAG_WINDOWS)
    pb2 = pb if pb in opts_b2 else int(rng.choice(opts_b2))
    c, d = draw_pair(far)
    if far_phase_rule == "toward_partner":
        blk_c, blk_d = blocking(c, d), blocking(d, c)
    else:
        blk_c, blk_d = [], []
    opts_c, rule_c = opt(blk_c, IX_SYNC_WINDOWS)
    pc = int(rng.choice(opts_c))
    opts_d, rule_d = opt(blk_d, IX_SYNC_WINDOWS)
    pd = int(rng.choice(opts_d))
    sync, stag = IX_SYNC_WINDOWS, IX_STAG_WINDOWS
    rows = [("ix_adj_sync", (a, b), ((pa, sync), (pb, sync)), (rule_a, rule_b)),
            ("ix_adj_stag", (a, b), ((pa, sync), (pb2, stag)), (rule_a, rule_b2)),
            ("ix_far_sync", (c, d), ((pc, sync), (pd, sync)), (rule_c, rule_d))]
    out = []
    for kind, pair, holds, rules in rows:
        cmd = _hold(n_windows, n_nodes, [(node, p, w) for node, (p, w) in zip(pair, holds)])
        out.append(Candidate(kind, "interaction", cmd, ix_kind=kind, ix_pair=(int(pair[0]), int(pair[1])),
                             ix_hops=int(hops[pair[0], pair[1]]), ix_windows=tuple(w for _, w in holds),
                             ix_phase_rule=tuple(rules)))
    return out


def spatial_singletons(interaction: Sequence[Candidate]) -> list[Candidate]:
    """Per interaction candidate, one branch per held intersection keeping only that intersection's actions. They are
    separate from the temporal singletons (`singletons`): own group, `source` an interaction candidate."""
    out = []
    for c in interaction:
        for node in c.ix_pair:
            cmd = np.full_like(c.command, FOLLOW_CYCLE)
            cmd[:, node] = c.command[:, node]
            out.append(Candidate(f"{c.candidate_id}__n{node}", "spatial_singleton", cmd, source=c.candidate_id,
                                 ix_kind=c.ix_kind, ix_pair=c.ix_pair, ix_hops=c.ix_hops, ix_windows=c.ix_windows,
                                 ix_phase_rule=c.ix_phase_rule, singleton_node=int(node)))
    return out


def action_meta(c: Candidate, horizons: Sequence[int], root_step: int, cycle: Sequence[int], width: Any,
                dec: int) -> dict[str, Any]:
    m, d, dose = extent_and_duration(c.command)
    out = {"H": list(horizons), "m": m, "d": d, "dose": dose,
           "hamming_to_fixed": hamming_to_fixed(c.command, root_step, cycle, width, dec),
           "candidate_type": c.group, "rank_set_id": c.rank_set_id, "rank_origin": c.rank_origin,
           "source": c.source, "singleton_window": c.singleton_window,
           "grid_cell": list(c.grid_cell) if c.grid_cell else None,
           "changed_nodes": [int(i) for i in np.nonzero((c.command != FOLLOW_CYCLE).any(axis=0))[0]],
           "divergence_decision": first_divergence(c.command)}
    if c.ix_kind is not None:            # interaction family only
        out.update({"ix_kind": c.ix_kind, "ix_pair": list(c.ix_pair), "ix_hops": c.ix_hops,
                    "ix_windows": [list(w) for w in c.ix_windows], "ix_phase_rule": list(c.ix_phase_rule),
                    "singleton_node": c.singleton_node})
    return out


# ------------------------------------------------------------------------------------ steps, counts


def hash_steps_for_root(root_step: int, pre_offsets: Sequence[int], decisions: int, dec: int) -> list[int]:
    return sorted({root_step + o for o in pre_offsets} | {root_step + k * dec for k in range(decisions + 1)})


# ------------------------------------------------------------------------------- per-root family rotation


DESIGNED_IDS = ("dur_d1", "dur_d2", "dur_d4", "dur_d6", "ext_m2_d2", "ext_m4_d2", "ext_m8_d2",
                *[f"rank_{i}" for i in range(6)], *[f"grid_{i}" for i in range(3)])


def rotation_slot(rotation: dict[str, Any] | None, day_order: int, root_index: int) -> dict[str, Any] | None:
    """The family slot of one root under `design.root_rotation` (WorldST-T196; None without a rotation).

    Slot index = (day order + root index) mod the number of slots, so with 4 roots per day and 2 slots every root kind
    (low, mid, high, imbalance) alternates between the slots from one day to the next. Every root draws the full design
    from its stream (`build_candidates`, then `build_interaction`) and keeps only the slot's members, so the members a
    root keeps are the ones the unrotated design would have drawn there."""
    if not rotation:
        return None
    slots = rotation["slots"]
    slot = dict(slots[(int(day_order) + int(root_index)) % len(slots)])
    slot["index"] = (int(day_order) + int(root_index)) % len(slots)
    keep = set(rotation.get("always", [])) | set(slot.get("candidates", []))
    unknown = sorted(c for c in keep if c not in DESIGNED_IDS)
    if unknown:
        raise ValueError(f"root_rotation names unknown candidates {unknown}")
    slot["keep"] = sorted(keep, key=DESIGNED_IDS.index)
    if slot.get("repeat", REPEAT_TARGET) not in keep:
        raise ValueError(f"the repeat target of slot {slot['index']} is not kept at its roots")
    return slot
