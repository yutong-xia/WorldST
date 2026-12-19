"""Known-answer tests of the evaluator's candidate order, subset check and coverage, and of the order-independent
costs (numpy, pyyaml).

    PYTHONPATH=src python -m pytest tests/test_evaluation_fixes.py
"""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from test_robust import SPD, STEP, Reuse, water_cfg, water_out, write_water_day   # noqa: F401  (fixture)
from worldst import evaluate as Ev
from worldst import metrics as Mt
from worldst.data import days
from worldst.predictors import Persistence


class ByPosition:
    """A predictor that knows the generation order: it returns the stored futures of the branch points in call order,
    candidate i in row i + 1, so it is exact if and only if the rows reach it in generation order."""

    def __init__(self, out):
        self.futures = []
        for d in days(out):
            for bp in d.branch_points():
                _, rows, _ = Ev.bp_inputs(bp, "water", SPD)
                self.futures.append(np.stack([bp.future(bp.reference, "flow_lps")] + [bp.future(a, "flow_lps") for a in rows]))
        self.i = 0

    def predict(self, history, plans):
        out = self.futures[self.i]
        self.i += 1
        return {"flow_lps": out}


def test_a_position_only_predictor_loses_its_advantage(water_out):
    cfg = water_cfg()
    assert Ev.evaluate(days(water_out), ByPosition(water_out), cfg, permute=False)["MAE_1:16"] == 0.0
    shuffled = Ev.evaluate(days(water_out), ByPosition(water_out), cfg)
    assert shuffled["MAE_1:16"] > 0.0 and shuffled["ENMAE@2"] > 0.0


def test_truth_and_persistence_score_the_same_with_and_without_the_permutation(water_out):
    cfg = water_cfg()
    for pred in ("truth", Persistence(), Reuse()):
        assert Ev.evaluate(days(water_out), pred, cfg) == Ev.evaluate(days(water_out), pred, cfg, permute=False)
    t = Ev.evaluate(days(water_out), "truth", cfg)
    assert t["MAE_1:16"] == 0.0


def test_the_order_is_deterministic_keeps_the_reference_and_is_inverted():
    a, b = Ev.presentation_order(5, "d5_r0_low_130", 6), Ev.presentation_order(5, "d5_r0_low_130", 6)
    assert np.array_equal(a, b) and sorted(a.tolist()) == list(range(6))
    assert not np.array_equal(a, Ev.presentation_order(5, "d5_r1_low_130", 6)) or not np.array_equal(
        a, Ev.presentation_order(6, "d5_r0_low_130", 6))

    class Echo:                       # returns the plans it was given, so the mapping back must restore the order
        def predict(self, history, plans):
            return {"flow_lps": plans[:, :, :].astype(float)}

    plans = np.arange(7 * 4 * 3).reshape(7, 4, 3).astype(np.int8)
    got = Ev.predict_shuffled(Echo(), {}, plans, a, "water")["flow_lps"]
    assert np.array_equal(got, plans)


def test_a_metric_configuration_of_another_subset_is_refused(water_out):
    with pytest.raises(ValueError, match="belongs to"):
        Ev.evaluate(days(water_out), Persistence(), water_cfg(subset="WorldST-Y"))
    with pytest.raises(ValueError, match="belongs to"):
        Ev.evaluate(days(water_out), Persistence(), water_cfg(domain="power"))


def test_coverage_reports_unevaluated_branch_points(water_out):
    cfg = water_cfg()
    full = Ev.evaluate(days(water_out), Persistence(), cfg)
    assert full["coverage"] == {"evaluated": 3, "expected": 3} and full["partial"] is False
    assert full["expected_source"] == "days given"
    p = Path(water_out) / "day_1" / "day.json"
    doc = json.loads(p.read_text())
    doc["roots"].append({"root_id": "d1_r1_low_150", "step": 150})          # a branch point without stored branches
    p.write_text(json.dumps(doc))
    part = Ev.evaluate(days(water_out), Persistence(), cfg)
    assert part["coverage"] == {"evaluated": 3, "expected": 4} and part["partial"] is True
    json.dumps(part, allow_nan=False)


def test_three_of_two_hundred_days_are_partial_against_the_full_split(water_out, tmp_path, monkeypatch):
    gen = {"subset": "WorldST-X", "roots": {"per_day": 4},
           "days": [{"seed": s, "role": "val" if s <= 50 else "train"} for s in range(1, 201)]}
    (tmp_path / "worldst_x.yaml").write_text(yaml.safe_dump(gen))
    monkeypatch.setattr(Ev, "GENERATION_DIR", tmp_path)
    assert Ev.split_branch_points("WorldST-X", {"val"}) == 200 and Ev.split_branch_points("WorldST-X", {"val", "train"}) == 800
    got = Ev.evaluate(days(water_out), Persistence(), water_cfg())          # 3 val days of the 50 of the split
    assert got["coverage"] == {"evaluated": 3, "expected": 200} and got["partial"] is True
    assert got["expected_source"] == "generation config"
    assert Ev.evaluate(days(water_out), Persistence(), water_cfg(), expected_branch_points=3)["partial"] is False


def test_the_released_configurations_give_the_split_sizes():
    assert Ev.split_branch_points("WorldST-W40", {"test"}) == 200 and Ev.split_branch_points("WorldST-T196", {"train", "val", "test"}) == 800
    assert Ev.split_branch_points("WorldST-Nope", {"test"}) is None


# ------------------------------------------------------------------------------------------------ costs


def _perms(rng, shape, n=20):
    for _ in range(n):
        yield rng.permutation(shape[0]), rng.permutation(shape[1])


def test_costs_do_not_depend_on_the_order_of_their_terms():
    rng = np.random.default_rng(0)
    F, P = 32, 12
    flow = rng.lognormal(0.0, 3.0, size=(F, P))
    d, c, tau = np.full(P, 0.3), np.full(P, 100.0), np.zeros(P)
    base = Mt.water_cost(flow, d, c, tau)
    for pf, pp in _perms(rng, (F, P)):
        assert Mt.water_cost(flow[pf][:, pp], d[pp], c[pp], tau[pp]) == base
    L = 20
    rho, sbar = rng.uniform(80, 220, size=(F, L)), rng.uniform(1, 400, size=L)
    served, demand = rng.uniform(900, 1000, size=F), np.full(F, 1000.0)
    base = Mt.power_cost(rho, served, demand, sbar)
    for pf, pl in _perms(rng, (F, L)):
        assert Mt.power_cost(rho[pf][:, pl], served[pf], demand[pf], sbar[pl]) == base
    wait = rng.integers(0, 40, size=(48, 7, 12)).astype(np.float64) * 0.1
    base = Mt.traffic_cost(wait)
    assert Mt.traffic_cost(wait[rng.permutation(48)][:, rng.permutation(7)]) == base
    # a batch of candidates is reduced per candidate
    assert np.array_equal(Mt.water_cost(np.stack([flow, flow[::-1]]), d, c, tau), [Mt.water_cost(flow, d, c, tau)] * 2)


def test_schedules_with_the_same_terms_tie_exactly_and_score_one():
    rng = np.random.default_rng(1)
    flow = rng.lognormal(0.0, 3.0, size=(32, 12))
    d, c, tau = np.full(12, 0.3), np.full(12, 100.0), np.zeros(12)
    cands = np.stack([flow[rng.permutation(32)] for _ in range(6)])
    cost = Mt.water_cost(cands, d, c, tau)
    assert len(np.unique(cost)) == 1                       # bitwise identical, no tolerance involved
    assert Mt.top1_regret(cost, np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])) == 1.0


def test_costs_that_differ_by_a_small_amount_stay_distinct():
    w = np.zeros((2, 48, 3, 12))
    w[0, 0, 0, 0] = 1.0e6
    w[1, 0, 0, 0] = 1.0e6 * (1 + 1e-9)
    c = Mt.traffic_cost(w)
    assert c[0] < c[1]
    assert Mt.top1_regret(c, np.array([1.0, 3.0])) == 0.0         # the lower cost is picked alone, not tied
