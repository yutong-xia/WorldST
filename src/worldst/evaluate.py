"""Evaluate a predictor on the branches of generated days: MAE_1:16, ENMAE at the primary step with its coverage, and
nRegret of every ranking task with the numbers of usable and non-degenerate sets.

    PYTHONPATH=src python -m worldst.evaluate --metrics configs/metrics/worldst_w40.yaml --data out/WorldST-W40

The predictor receives, per branch point, the observed history and the plans of all its branches plus the reference
plan (`worldst.predictors`); `--predictor persistence` is the reference predictor, `--predictor truth` returns the
stored futures (a check of the evaluator: MAE, ENMAE and nRegret are 0).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from . import metrics as Mt
from .data import STATE_KEYS, BranchPoint, Day, days
from .predictors import Persistence

LOADED = ("complete", "physical_termination")      # invalid and unattributed branches are not evaluated


def bp_inputs(bp: BranchPoint, domain: str, spd: int) -> tuple[dict[str, np.ndarray], list[dict], list[dict]]:
    """History, per-branch truth and sidecars of one branch point (repeats and failed branches left out)."""
    ref = bp.reference
    if domain == "traffic":
        hist = {"lane_count": bp.history(ref, "lane_count")[-90:], "lane_wait": bp.history(ref, "lane_wait")[-90:],
                "frame_t": bp.history(ref, "frame_t")[-90:]}
        hist["phase"] = np.asarray(ref["phase_applied_1s"])[hist["frame_t"] - 1]
    else:
        h = 288 if domain == "power" else 96
        keys = ("rho_pct", "line_status", "served_load_mw") if domain == "power" else ("flow_lps", "link_status")
        hist = {k: bp.history(ref, k)[-h:] for k in keys}
        hist["frame_t"] = bp.history(ref, "frame_t")[-h:]
        hist["command"] = np.zeros((h,) + np.asarray(ref["line_status" if domain == "power" else "link_status"]).shape[1:],
                                   np.int8)
    rows, metas = [], []
    for rid in bp.branch_ids:
        arr, meta = bp.branch(rid)
        if meta["kind"] == "repeat" or (domain != "traffic" and meta["outcome"]["class"] not in LOADED):
            continue
        rows.append(arr)
        metas.append(meta)
    return hist, rows, metas


def plan_of(meta: dict[str, Any], domain: str, spd: int) -> np.ndarray:
    if domain == "traffic":
        return np.asarray(meta["recipe"]["action_command"], dtype=np.int8)
    return np.repeat(np.asarray(meta["recipe"]["command"], dtype=np.int8), spd, axis=0)


def state(pred: dict[str, np.ndarray], domain: str) -> np.ndarray:
    """(K, F, U) evaluated state: traffic lane counts and waits per intersection; power rho; water flows. Always a copy,
    so a predictor that reuses its output buffers cannot overwrite what was kept."""
    if domain == "traffic":
        x = np.concatenate([np.asarray(pred["lane_count"]), np.asarray(pred["lane_wait"])], axis=-1)
        return x.reshape(x.shape[0], x.shape[1], -1).astype(np.float64)
    return np.array(pred["rho_pct" if domain == "power" else "flow_lps"], dtype=np.float64, copy=True)


def checked_prediction(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray], ok: np.ndarray,
                       domain: str) -> dict[str, np.ndarray]:
    """A copy of the predictor's output after checks: every evaluated key is present, numeric, of the shape of the
    stored futures (K, F, ...) and finite at the valid frames (`ok` (K, F))."""
    out = {}
    for key in STATE_KEYS[domain]:
        if not isinstance(pred, dict) or key not in pred:
            raise ValueError(f"the predictor returned no '{key}' (needs {STATE_KEYS[domain]})")
        x = np.array(pred[key], copy=True)
        if x.dtype.kind not in "fiub":
            raise ValueError(f"predicted '{key}' has dtype {x.dtype}, not numeric")
        Mt.require_same_shape(f"predicted '{key}'", x, truth[key])
        Mt.require_finite(f"predicted '{key}'", x, ok.reshape(ok.shape + (1,) * (x.ndim - 2)) & np.ones(x.shape, bool))
        out[key] = x
    return out


GENERATION_DIR = Path(__file__).resolve().parents[2] / "configs" / "generation"


def split_branch_points(subset: str, roles: set[str]) -> int | None:
    """Branch points of the full split(s) `roles` of a subset: the days of that role in the generation configuration times
    its roots per day. None when the configuration is not at hand (an installed copy without `configs/`)."""
    path = GENERATION_DIR / f"worldst_{subset.split('-', 1)[-1].lower()}.yaml"
    if not path.is_file():
        return None
    gen = yaml.safe_load(path.read_text())
    return sum(1 for d in gen["days"] if d["role"] in roles) * int(gen["roots"]["per_day"])


def presentation_order(day_seed: int, root_id: str, n: int) -> np.ndarray:
    """Deterministic permutation of the `n` non-reference candidates of one branch point (seeded by the day and the branch
    point id): the predictor sees candidate `order[j]` in row j + 1, so a generation-order position carries no
    information. Row 0 is the reference plan and stays."""
    rng = np.random.default_rng([int(day_seed), zlib.crc32(root_id.encode())])
    return rng.permutation(n)


def predict_shuffled(predictor: Any, hist: dict, plans: np.ndarray, order: np.ndarray, domain: str) -> dict:
    """`predictor.predict` on the plans with candidates in `order` (reference row 0 first); the state arrays of the result
    are mapped back to the original candidate order before scoring."""
    shuffled = np.concatenate([plans[:1], plans[1:][order]])
    pred = predictor.predict(hist, shuffled)
    if not isinstance(pred, dict):
        return pred
    back = np.concatenate([[0], 1 + np.argsort(order)])
    out = dict(pred)
    for key in STATE_KEYS[domain]:
        if key in pred:
            x = np.asarray(pred[key])
            if x.ndim and x.shape[0] == len(back):
                out[key] = x[back]
    return out


def evaluate(day_list: list[Day], predictor: Any, cfg: Mt.MetricConfig, permute: bool = True,
             expected_branch_points: int | None = None) -> dict[str, Any]:
    """Metrics of a predictor over the days. One day is in memory at a time: each branch point contributes its
    per-branch, per-step error sums, effect sums, costs and sidecars (small), the day's baseline is released after
    its last branch point, and the metrics are computed from the concatenated per-branch parts. The averaging is that
    of `metrics`: sums over all branches, not a mean of daily means.

    The days must belong to the subset of `cfg` (a metric configuration of another subset is refused). The candidates
    reach the predictor in a per-branch-point random order (`permute`; switched off only by tests) and the output
    reports `coverage` = {evaluated, expected} branch points; `expected` counts the branch points of the FULL split(s) of
    the given days (the generation configuration's days of that role times its roots per day, or `expected_branch_points`),
    so a part of the days is `partial`; `expected_source` says which count was used ("generation config", "argument",
    or "days given" when no configuration is at hand: then only the roots of the given days count)."""
    domain, spd, n_steps = cfg.domain, int(cfg.decision_frames), int(cfg.n_steps)
    if domain != "traffic" and int(cfg.cost_decisions) != n_steps:
        raise ValueError(f"cost_decisions={cfg.cost_decisions}: the power and water costs cover all n_steps={n_steps} "
                         "decisions, other values are not supported")
    keys = STATE_KEYS[domain]
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("mae_err", "mae_cnt", "err", "true", "true_last",
                                                          "valid_last", "n_aff")}
    meta, c_true, c_hat = [], [], []
    n_branches, n_bp, n_expected = 0, 0, 0
    adjacency, static = None, None
    for d in day_list:
        if d.domain != domain or d.subset != cfg.subset:
            raise ValueError(f"day {d.dir.name} belongs to {d.subset} ({d.domain}), the metric configuration to "
                             f"{cfg.subset} ({domain})")
        if domain == "traffic":
            adjacency = np.asarray(d.doc["network"]["adjacency"])
        else:
            static = d.doc["network"]["static"]
        for bp in d.branch_points():
            n_expected += 1
            hist, rows, metas = bp_inputs(bp, domain, spd)
            if not rows:
                continue
            n_bp += 1
            truth = {k: np.stack([bp.future(bp.reference, k)] + [bp.future(a, k) for a in rows]) for k in keys}
            ok = np.stack([np.ones(spd * n_steps, bool)] + [bp.future(a, "valid") if "valid" in a else
                                                             np.ones(spd * n_steps, bool) for a in rows])
            if domain == "traffic":
                ref_plan = np.full_like(plan_of(metas[0], domain, spd), -1)
            else:
                ref_plan = np.zeros_like(plan_of(metas[0], domain, spd))
            plans = np.stack([ref_plan] + [plan_of(m, domain, spd) for m in metas])
            if isinstance(predictor, str) and predictor == "truth":
                pred = truth
            elif permute:
                pred = predict_shuffled(predictor, hist, plans, presentation_order(d.seed, bp.root_id, len(rows)), domain)
            else:
                pred = predictor.predict(hist, plans)
            pred = checked_prediction(pred, truth, ok, domain)
            ys, ys_hat = state(truth, domain), state(pred, domain)
            if domain == "traffic":
                ct = Mt.traffic_cost(truth["lane_wait"], int(cfg.cost_decisions), int(cfg.frame_seconds))
                ch = Mt.traffic_cost(pred["lane_wait"], int(cfg.cost_decisions), int(cfg.frame_seconds))
            elif domain == "power":
                demand = np.broadcast_to(truth["served_load_mw"][0], truth["served_load_mw"].shape)
                ct = Mt.power_cost(truth["rho_pct"], truth["served_load_mw"], demand, static["sbar_mva"], ok,
                                   float(cfg.overload_weight), float(cfg.frame_hours))
                ch = Mt.power_cost(pred["rho_pct"], pred["served_load_mw"], demand,
                                   static["sbar_mva"], None, float(cfg.overload_weight), float(cfg.frame_hours))
            else:
                args = (static["diameter_m"], static["roughness"], cfg.tau_cond_pa, cfg.pipe_index)
                ct = Mt.water_cost(truth["flow_lps"], *args, valid=ok)
                ch = Mt.water_cost(pred["flow_lps"], *args)
            Mt.require_finite("predicted cost", np.asarray(ch, dtype=np.float64))
            meta.extend(metas)
            c_true.extend(ct[1:]); c_hat.extend(ch[1:])
            sel = Mt.rollout_rows(metas, cfg)
            if not sel.any():
                continue
            y, y_hat, v = ys[1:][sel], ys_hat[1:][sel], ok[1:][sel]
            err, cnt = Mt.state_mae_parts(y_hat, y, spd, n_steps, v)
            region = None
            if domain == "traffic":
                changed = [m["action_meta"].get("changed_nodes", []) for m in metas]
                region = Mt.affected_mask([changed[i] for i in np.flatnonzero(sel)], adjacency, int(cfg.affected_hops),
                                          int(cfg.channels))
                parts["n_aff"].append(region.reshape(region.shape[0], -1, int(cfg.channels))[:, :, 0].sum(axis=1))
            sums = Mt.response_sums(y_hat, y, ys_hat[:1], ys[:1], np.zeros(len(y), np.int64), spd, n_steps, region, v)
            parts["mae_err"].append(err); parts["mae_cnt"].append(cnt)
            for k in ("err", "true", "true_last", "valid_last"):
                parts[k].append(sums[k])
            n_branches += len(y)
        d.release()
    if not n_branches:
        raise ValueError("no evaluable branch in the given days")
    cat = {k: np.concatenate(v) for k, v in parts.items() if v}
    mae = cat["mae_err"].sum(axis=0) / cat["mae_cnt"].sum(axis=0)
    sums = {k: cat[k] for k in ("err", "true", "true_last", "valid_last")}
    if domain == "traffic":
        eligible = Mt.eligible_traffic(sums, cat["n_aff"], spd, float(cfg.min_effect_per_node_frame))
    else:
        eligible = Mt.eligible_switch(sums, float(cfg.effect_tau))
    k = int(cfg.primary_effect_step)
    value, coverage = Mt.enmae(sums, eligible, k)
    source = "argument"
    if expected_branch_points is None:
        expected_branch_points = split_branch_points(cfg.subset, {d.role for d in day_list})
        source = "generation config"
    if expected_branch_points is None:
        expected_branch_points, source = n_expected, "days given"
    expected_branch_points = max(int(expected_branch_points), n_expected)
    out = {"subset": cfg.subset, "days": len(day_list), "branches": n_branches,
           "coverage": {"evaluated": n_bp, "expected": expected_branch_points}, "expected_source": source,
           "partial": n_bp < expected_branch_points, "MAE_1:16": float(mae.mean()),
           f"ENMAE@{k}": value, f"ENMAE@{k}_coverage": coverage,
           f"ENMAE@{k}_n_eligible": int(eligible[:, k - 1].sum()),
           "ranking": Mt.ranking(meta, np.asarray(c_hat, np.float64), np.asarray(c_true, np.float64), cfg)}
    return json_safe(out)


def json_safe(o: Any) -> Any:
    """The metrics with NaN replaced by None (JSON null): a metric whose denominator is zero is undefined, not NaN."""
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True, help="configs/metrics/worldst_<subset>.yaml")
    ap.add_argument("--data", required=True, help="the subset directory (OUT with day_<seed>/)")
    ap.add_argument("--split", default=None, choices=["train", "val", "test"], help="evaluate one split only")
    ap.add_argument("--predictor", default="persistence", choices=["persistence", "truth"])
    a = ap.parse_args()
    cfg = Mt.MetricConfig.load(a.metrics)
    day_list = days(a.data, a.split)
    if not day_list:
        raise SystemExit(f"no complete day under {a.data}")
    predictor = Persistence() if a.predictor == "persistence" else "truth"
    print(json.dumps(evaluate(day_list, predictor, cfg), indent=1, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
