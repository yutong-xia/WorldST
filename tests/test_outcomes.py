"""Known-answer tests on synthetic inputs: refused-command reasons, exclusion reasons, strict JSON
and the Interact's partial reference comparison (numpy, pyyaml).

    PYTHONPATH=src python -m pytest tests/test_outcomes.py   (or: PYTHONPATH=src python tests/test_outcomes.py)
"""
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from worldst.interact import compare_to_reference
from worldst.switching import design as D
from worldst.switching import power as P
from worldst.switching import store as S
from worldst.switching.network import build_unit_graph


def triangle():
    return build_unit_graph("power", ["a", "b", "c"], ["s0", "s1", "s2"], np.array([[0, 1], [1, 2], [2, 0]]))


def classify(refused, outages):
    return P.classify(triangle(), None, [], None, [], [], refused, None, set(), True, outages)


def test_refused_outage_and_refused_restoration_have_their_own_reasons():
    out = classify([5, 9], [5, 9])
    assert out["class"] == "complete" and out["reason"] == "outage_refused_line_already_tripped"
    assert out["refused_after_protection_trip"] == [5, 9]
    out = classify([5], [])
    assert out["class"] == "complete" and out["reason"] == "restoration_refused_after_protection_trip"
    assert classify([5, 9], [5])["reason"] == "restoration_refused_after_protection_trip"   # mixed: a restoration
    assert classify([], [])["reason"] == ""


def test_exclusion_reason_tells_too_few_units_from_an_exhausted_draw_budget():
    g, rng = triangle(), np.random.default_rng(0)
    assert D._none_reason(D._Drawer(rng, g, [0], []), 2) == {"reason": "no_admissible_units"}
    dr = D._Drawer(rng, g, [0, 1, 2], [])          # any two of three lines out isolate a bus: no draw is admissible
    assert dr.subset(2) is None
    assert D._none_reason(dr, 2) == {"reason": "draw_budget_exhausted"}


def test_build_root_records_the_exhausted_draw_budget():
    cfg = {"rule_epsilon": 0.3, "rule_name": "lowest_score", "singletons_max_m": 4, "singletons_cap": 4}
    root = D.build_root(np.random.default_rng(1), triangle(), [0, 1, 2], {}, [], np.zeros(3), 0, 16, 4,
                        {"max_status_changed": None, "cooldown_steps": None}, cfg, "r")
    reasons = {e["candidate_id"]: e["reason"] for e in root.excluded}
    assert reasons["rank_0"] == "draw_budget_exhausted"
    assert "no_admissible_units" not in {reasons[k] for k in reasons if k.startswith("rank_")}


def test_json_writers_refuse_non_finite_floats():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError):
            S.write_json(Path(d) / "day.json", {"static": {"length_m": [1.0, float("nan")]}})
        with pytest.raises(ValueError):
            S.write_json(Path(d) / "day2.json", {"x": np.float32("inf")})
        S.write_json(Path(d) / "ok.json", {"length_m": [1.0, None]})
        assert json.loads((Path(d) / "ok.json").read_text()) == {"length_m": [1.0, None]}


def test_reference_comparison_covers_only_the_stored_frames():
    base_t = np.arange(0, 100, 10)
    base = {"frame_t": base_t, "lane_count": np.arange(10.0)[:, None, None] * np.ones((10, 3, 1)),
            "lane_wait": np.zeros((10, 3, 1))}

    def rec(t):
        i = np.searchsorted(base_t, np.minimum(t, 90))
        return {"frame_t": t, "lanes": np.concatenate([base["lane_count"][i], base["lane_wait"][i]], axis=-1)}
    full = compare_to_reference(base, rec(np.arange(20, 80, 10)))
    assert full == {"matches_stored_reference": True, "compared_frames": 6, "episode_frames": 6}
    part = compare_to_reference(base, rec(np.arange(50, 130, 10)))       # runs past the end of the stored day
    assert part == {"matches_stored_reference": True, "compared_frames": 5, "episode_frames": 8}
    bad = rec(np.arange(50, 130, 10))
    bad["lanes"][1] += 1
    assert compare_to_reference(base, bad)["matches_stored_reference"] is False


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"{n}: pass")
