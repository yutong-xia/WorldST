"""Evaluation of predicted branch futures: state error, response error, ranking regret and the task costs. Pure numpy.

Inputs are model-agnostic. For S branches and P branch points, with F = 16 decisions x `decision_frames` future frames
and U state entries per frame:
* `y_hat`, `y` (S, F, U): predicted and true future of each branch;
* `y0_hat`, `y0` (P, F, U): the same model's prediction and the truth under the reference plan at each branch point;
* `bp` (S,): the branch point of each branch; `valid` (S, F): frames with a valid state (power: before a blackout);
* `meta`: one sidecar per branch (`kind`, `action_meta`, set identifiers).
The response is dX = y - y0[bp] and its prediction dX_hat = y_hat - y0_hat[bp]. Step k covers the k-th decision's frames.

* MAE_k = sum |y_hat - y| / #valid entries at step k over the standard plan bank; MAE_1:16 is the mean over k = 1..16.
* ENMAE_k = sum |dX_hat - dX| / sum |dX| over the branches whose true response at step k reaches the training-fixed
  threshold (others are not eligible; coverage = eligible / branches). Traffic: over the affected region (the acted
  intersections and their neighbours), eligible when the affected sum of |dX| reaches 0.5 per affected intersection and
  frame; power and water: over the whole system, eligible when sum |dX| at the step's last frame reaches tau. A
  prediction that ignores the action (dX_hat = 0) scores exactly 1.
* nRegret of a ranking set = (C_pick - C_best) / (mean C - C_best), the pick being the plan of lowest predicted cost (ties
  averaged): 0 picks the best plan, 1 is the set mean. Traffic: undefined when mean C - C_best is below 10
  vehicle-seconds. Power and water: a set is usable when all six members are present and none is invalid or
  unattributed, and non-degenerate when its true cost spread reaches the training-fixed floor; nRegret is averaged over
  the non-degenerate sets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .common import hop_distances

RHO_WATER, G_ACC = 1000.0, 9.81


@dataclass(frozen=True)
class MetricConfig:
    raw: dict[str, Any]

    @staticmethod
    def load(path: str | Path) -> "MetricConfig":
        return MetricConfig(yaml.safe_load(Path(path).read_text()))

    def __getattr__(self, key: str) -> Any:
        try:
            return self.raw[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


# ------------------------------------------------------------------------------------------------- costs


def exact_sum(x: np.ndarray, naxes: int) -> np.ndarray:
    """Sum over the last `naxes` axes, rounded once (math.fsum of the float64 terms of each leading index): the result does
    not depend on the order of the terms, so schedules whose cost terms are the same numbers in another order get the
    same bits and a tie stays an exact tie."""
    x = np.asarray(x, dtype=np.float64)
    lead = x.shape[:x.ndim - naxes]
    flat = x.reshape(lead + (-1,))
    out = np.empty(lead, dtype=np.float64)
    for idx in np.ndindex(*lead):
        out[idx] = math.fsum(flat[idx].tolist())
    return out


def traffic_cost(lane_wait: np.ndarray, decisions: int = 16, frame_seconds: int = 10) -> np.ndarray:
    """Waiting vehicle-seconds over the first `decisions` decisions: (..., F, N, 12) waiting counts -> (...)."""
    w = np.asarray(lane_wait, dtype=np.float64)
    return frame_seconds * exact_sum(w[..., :decisions * 3, :, :], 3)


def power_cost(rho_pct: np.ndarray, served_mw: np.ndarray, demand_mw: np.ndarray, sbar_mva: np.ndarray,
               valid: np.ndarray | None = None, overload_weight: float = 1.0,
               frame_hours: float = 1 / 12) -> np.ndarray:
    """Energy not served plus weighted overload energy (MWh): sum_t (D_t - S_t) dt + w sum_t sum_l max(rho/100 - 1, 0)
    Sbar_l dt. `rho_pct` (..., F, L), `served_mw` and `demand_mw` (..., F) (D_t: the reference plan's true served load,
    shared by every plan of a branch point); after a blackout (`valid` False) rho and S_t count as 0."""
    rho = np.asarray(rho_pct, dtype=np.float64)
    served = np.asarray(served_mw, dtype=np.float64)
    if valid is not None:
        v = np.asarray(valid, dtype=bool)
        rho = np.where(v[..., None], rho, 0.0)
        served = np.where(v, served, 0.0)
    over = np.clip(np.nan_to_num(rho) / 100.0 - 1.0, 0.0, None) * np.asarray(sbar_mva, dtype=np.float64)
    ens = np.asarray(demand_mw, dtype=np.float64) - served
    terms = np.concatenate([ens, overload_weight * over.reshape(over.shape[:-2] + (-1,))], axis=-1)
    per_hour = 1.0 / frame_hours                  # frames per hour, divided by (not multiplied by a reciprocal)
    if abs(per_hour - round(per_hour)) < 1e-9:
        per_hour = float(round(per_hour))
    return exact_sum(terms, 1) / per_hour


def wall_shear_pa(flow_lps: np.ndarray, diameter_m: np.ndarray, roughness: np.ndarray) -> np.ndarray:
    """Pipe wall shear tau = rho g (D/4) S in Pa from flows in L/s (last axis = pipes), with the Hazen-Williams headloss
    gradient S = 10.667 C^-1.852 D^-4.871 |q|^1.852 (q in m3/s). A closed pipe has zero shear."""
    q = np.abs(np.asarray(flow_lps, dtype=np.float64)) / 1000.0
    d, c = np.asarray(diameter_m, dtype=np.float64), np.asarray(roughness, dtype=np.float64)
    return RHO_WATER * G_ACC * (d / 4.0) * (10.667 * c ** -1.852 * d ** -4.871 * q ** 1.852)


def water_cost(flow_lps: np.ndarray, diameter_m: np.ndarray, roughness: np.ndarray, tau_cond_pa: np.ndarray,
               pipe_index: Sequence[int] | None = None, valid: np.ndarray | None = None) -> np.ndarray:
    """Excess wall shear (Pa x frame): sum over frames and pipes of max(0, tau - tau_cond). `flow_lps` (..., F, links);
    `pipe_index` selects the pipe columns (pumps carry no wall shear); an invalid frame contributes 0."""
    cols = slice(None) if pipe_index is None else np.asarray(pipe_index)
    d = np.asarray(diameter_m, dtype=np.float64)[cols]
    c = np.asarray(roughness, dtype=np.float64)[cols]
    tau = wall_shear_pa(np.asarray(flow_lps, dtype=np.float64)[..., cols], d, c)
    if valid is not None:
        tau = np.where(np.asarray(valid, dtype=bool)[..., None], tau, 0.0)
    return exact_sum(np.clip(tau - np.asarray(tau_cond_pa, dtype=np.float64), 0.0, None), 2)


# ------------------------------------------------------------------------------------------- state, response


def _per_step(x: np.ndarray, spd: int, k: int) -> np.ndarray:
    """(S, F, U) -> (S, k) sums over each step's frames and the entries."""
    s = x.shape[0]
    return x[:, :k * spd].reshape(s, k, spd, -1).sum(axis=(2, 3))


def require_same_shape(name: str, got: np.ndarray, want: np.ndarray) -> None:
    """A prediction must have exactly the shape of the truth it is scored against: broadcasting would hide a mistake."""
    if np.shape(got) != np.shape(want):
        raise ValueError(f"{name}: predicted shape {np.shape(got)} differs from the expected {np.shape(want)}")


def require_finite(name: str, x: np.ndarray, mask: np.ndarray | None = None) -> None:
    """`x` must be finite wherever `mask` (same shape as `x`, default: everywhere) is True."""
    bad = ~np.isfinite(x)
    if mask is not None:
        bad &= mask
    if bad.any():
        raise ValueError(f"{name}: {int(bad.sum())} non-finite value(s) at valid positions, first at "
                         f"{tuple(int(i) for i in np.argwhere(bad)[0])}")


def state_mae_parts(y_hat: np.ndarray, y: np.ndarray, spd: int, n_steps: int = 16,
                    valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-branch, per-step (S, n_steps) sums of |y_hat - y| and numbers of valid entries; `state_mae` adds them up over
    branches, so a caller may compute the parts of a few branches at a time and concatenate them."""
    y_hat, y = np.asarray(y_hat, dtype=np.float64), np.asarray(y, dtype=np.float64)
    require_same_shape("state", y_hat, y)
    v = np.ones(y.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    m = np.broadcast_to(v[:, :, None], y.shape).astype(np.float64)
    require_finite("state", y_hat, m > 0)
    err = np.where(m > 0, np.abs(y_hat - y), 0.0)
    return _per_step(err, spd, n_steps), _per_step(m, spd, n_steps)


def state_mae(y_hat: np.ndarray, y: np.ndarray, spd: int, n_steps: int = 16,
              valid: np.ndarray | None = None) -> np.ndarray:
    """(n_steps,) MAE_k over all branches, valid frames and entries; MAE_1:16 is its mean."""
    err, cnt = state_mae_parts(y_hat, y, spd, n_steps, valid)
    return err.sum(axis=0) / cnt.sum(axis=0)


def affected_mask(changed: Sequence[Sequence[int]], adjacency: np.ndarray, hops: int, channels: int) -> np.ndarray:
    """(S, N * channels) bool: the entries of the acted intersections and their neighbours within `hops`."""
    hops_ij = hop_distances(np.asarray(adjacency) > 0)
    reach = (hops_ij >= 0) & (hops_ij <= hops)
    n = reach.shape[0]
    out = np.zeros((len(changed), n), dtype=bool)
    for s, nodes in enumerate(changed):
        for i in nodes:
            out[s] |= reach[int(i)]
    return np.repeat(out, channels, axis=1)


def response_sums(y_hat: np.ndarray, y: np.ndarray, y0_hat: np.ndarray, y0: np.ndarray, bp: np.ndarray, spd: int,
                  n_steps: int = 16, region: np.ndarray | None = None,
                  valid: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-branch, per-step sums (S, n_steps): |dX_hat - dX| and |dX| over `region` (S, U) (default: every entry) and
    valid frames, and |dX| at each step's last frame."""
    bp = np.asarray(bp, dtype=np.int64)
    require_same_shape("state", y_hat, y)
    require_same_shape("reference state", y0_hat, y0)
    dx = np.asarray(y, dtype=np.float64) - np.asarray(y0, dtype=np.float64)[bp]
    dx_hat = np.asarray(y_hat, dtype=np.float64) - np.asarray(y0_hat, dtype=np.float64)[bp]
    v = np.ones(dx.shape[:2], dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    m = v[:, :, None] & (np.ones(dx.shape[2], dtype=bool)[None, None] if region is None else
                         np.asarray(region, dtype=bool)[:, None, :])
    require_finite("response", dx_hat, m)
    err = np.where(m, np.abs(dx_hat - dx), 0.0)
    true = np.where(m, np.abs(dx), 0.0)
    last = true[:, spd - 1:n_steps * spd:spd].sum(axis=-1)
    return {"err": _per_step(err, spd, n_steps), "true": _per_step(true, spd, n_steps), "true_last": last,
            "valid_last": v[:, spd - 1:n_steps * spd:spd]}


def enmae(sums: dict[str, np.ndarray], eligible: np.ndarray, k: int) -> tuple[float, float]:
    """(ENMAE_k, coverage) from `response_sums` and the (S, n_steps) eligibility."""
    ok = np.asarray(eligible, dtype=bool)[:, k - 1]
    den = float(sums["true"][ok, k - 1].sum())
    value = float(sums["err"][ok, k - 1].sum()) / den if den > 0 else float("nan")
    return value, float(ok.mean()) if ok.size else float("nan")


def eligible_traffic(sums: dict[str, np.ndarray], n_affected_nodes: np.ndarray, spd: int,
                     min_effect: float = 0.5) -> np.ndarray:
    """(S, n_steps): the affected sum |dX| of the step reaches `min_effect` per affected intersection and frame."""
    n = np.asarray(n_affected_nodes, dtype=np.float64)[:, None]
    return (sums["true"] >= min_effect * n * spd) & (n > 0)


def eligible_switch(sums: dict[str, np.ndarray], tau: float) -> np.ndarray:
    """(S, n_steps): the step's last frame is valid and its sum |dX| reaches `tau`."""
    return sums["valid_last"] & (sums["true_last"] >= tau)


# ------------------------------------------------------------------------------------------------ ranking


def top1_regret(pred: np.ndarray, true: np.ndarray, min_den: float = 0.0) -> float:
    """Normalised regret of picking the plan of lowest predicted cost (ties: mean over the tied picks); NaN when
    mean C - C_best is below `min_den`."""
    pred, true = np.asarray(pred, dtype=np.float64), np.asarray(true, dtype=np.float64)
    picked = true[np.nonzero(pred == pred.min())[0]]
    raw = float((picked[0] if np.all(picked == picked[0]) else picked.mean()) - true.min())
    den = float(true.mean() - true.min())
    return raw / den if den >= min_den and den > 0 else float("nan")


def ranking_sets(meta: Sequence[dict[str, Any]], group: str, key: str) -> dict[str, list[int]]:
    """Set id -> member positions, over designed plans (kind candidate) of the given group."""
    sets: dict[str, list[int]] = {}
    for s, m in enumerate(meta):
        am = m.get("action_meta") or {}
        if m["kind"] == "candidate" and am.get("candidate_type") == group and am.get(key):
            sets.setdefault(am[key], []).append(s)
    return sets


def ranking(meta: Sequence[dict[str, Any]], c_hat: np.ndarray, c_true: np.ndarray, cfg: MetricConfig) -> dict[str, Any]:
    """Per ranking task: number of sets, usable and non-degenerate sets, the mean nRegret over the `nregret_n` sets whose
    denominator is positive, and None (JSON null) instead of NaN when there is none."""
    out = {}
    usable_class = ("complete", "physical_termination")
    for task, group, key in cfg.ranking_tasks:
        sets = ranking_sets(meta, group, key)
        n_usable, n_nondeg, values = 0, 0, []
        for sid, mem in sorted(sets.items()):
            if cfg.domain != "traffic":
                classes = [(meta[i].get("outcome") or {}).get("class") for i in mem]
                if len(mem) != cfg.set_size or any(c not in usable_class for c in classes):
                    continue
                n_usable += 1
                t = c_true[mem]
                if t.max() - t.min() < cfg.degenerate_floor:
                    continue
                n_nondeg += 1
                values.append(top1_regret(c_hat[mem], t, 0.0))
            else:
                if len(mem) != cfg.set_size:
                    continue
                n_usable += 1
                values.append(top1_regret(c_hat[mem], c_true[mem], cfg.regret_min_denominator))
        v = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(v)
        out[task] = {"n_sets": len(sets), "n_usable": n_usable,
                     **({"n_nondegenerate": n_nondeg} if cfg.domain != "traffic" else {}),
                     "nregret": float(v[ok].mean()) if ok.any() else None, "nregret_n": int(ok.sum())}
    return out


def rollout_rows(meta: Sequence[dict[str, Any]], cfg: MetricConfig) -> np.ndarray:
    """(S,) bool: the standard plan bank (designed plans and their temporal singletons)."""
    return np.asarray([m["kind"] in cfg.rollout_kinds and (m.get("action_meta") or {}).get("candidate_type")
                       in cfg.rollout_groups for m in meta], dtype=bool)
