"""Known-answer tests of the evaluator and the task costs on synthetic arrays (numpy, pyyaml).

    PYTHONPATH=src python -m pytest tests/test_metrics.py   (or: PYTHONPATH=src python tests/test_metrics.py)
"""
import numpy as np

from worldst import metrics as Mt

SPD, K, U, P = 2, 16, 5, 3


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    y0 = rng.normal(size=(P, SPD * K, U))
    bp = np.repeat(np.arange(P), 4)
    y = y0[bp] + rng.normal(scale=2.0, size=(len(bp), SPD * K, U))
    return y, y0, bp


def test_ignore_action_scores_one_and_truth_scores_zero():
    y, y0, bp = synthetic()
    pred0 = y0 + 0.3                                     # any prediction that ignores the action
    s = Mt.response_sums(np.repeat(pred0, 4, axis=0), y, pred0, y0, bp, SPD, K)
    ok = Mt.eligible_switch(s, 0.5)
    for k in (1, 2, 8, 16):
        assert Mt.enmae(s, ok, k)[0] == 1.0
    s = Mt.response_sums(y, y, y0, y0, bp, SPD, K)
    assert all(Mt.enmae(s, ok, k)[0] == 0.0 for k in (1, 2, 8, 16))
    assert np.all(Mt.state_mae(y, y, SPD, K) == 0.0)


def test_eligibility_and_coverage():
    y, y0, bp = synthetic()
    s = Mt.response_sums(y, y, y0, y0, bp, SPD, K)
    ok = Mt.eligible_switch(s, np.inf)
    value, coverage = Mt.enmae(s, ok, 1)
    assert np.isnan(value) and coverage == 0.0
    valid = np.ones(y.shape[:2], bool)
    valid[0, SPD - 1] = False                            # an invalid last frame makes step 1 ineligible
    s = Mt.response_sums(y, y, y0, y0, bp, SPD, K, valid=valid)
    assert not Mt.eligible_switch(s, 0.0)[0, 0] and Mt.eligible_switch(s, 0.0)[1, 0]


def test_traffic_affected_region_and_gate():
    adj = np.eye(4) + np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)    # a path of four intersections
    region = Mt.affected_mask([[0], [3]], adj, 1, 24)
    assert region.reshape(2, 4, 24)[:, :, 0].tolist() == [[True, True, False, False], [False, False, True, True]]
    dx = np.zeros((2, 3 * K, 4 * 24))
    dx[0, :3, :24] = 0.5 / 24                            # exactly 0.5 per affected intersection and frame at step 1
    s = Mt.response_sums(dx, dx, np.zeros((1, 3 * K, 96)), np.zeros((1, 3 * K, 96)), np.zeros(2, int), 3, K, region)
    ok = Mt.eligible_traffic(s, np.array([2, 2]), 3, 0.25)
    assert ok[0, 0] and not ok[0, 1] and not ok[1].any()


def test_regret():
    true = np.array([5.0, 1.0, 3.0, 7.0, 2.0, 6.0])
    assert Mt.top1_regret(true, true) == 0.0
    assert Mt.top1_regret(np.zeros(6), true) == 1.0                  # all tied: the expected pick is the set mean
    assert Mt.top1_regret(-true, true) == (7.0 - 1.0) / (true.mean() - 1.0)
    assert np.isnan(Mt.top1_regret(np.zeros(6), np.full(6, 2.0), 10.0))


def test_costs():
    w = np.zeros((2, 48, 3, 12))
    w[1, 0, 0, 0] = 2
    assert Mt.traffic_cost(w).tolist() == [0.0, 20.0]
    assert Mt.traffic_cost(w, decisions=0).tolist() == [0.0, 0.0]
    rho = np.full((4, 2), 150.0)
    c = Mt.power_cost(rho, np.full(4, 9.0), np.full(4, 10.0), np.array([2.0, 0.0]), frame_hours=0.5)
    assert c == (4 * 1.0 + 4 * 0.5 * 2.0) * 0.5
    valid = np.array([True, True, False, False])         # after a blackout: served 0, loading 0
    assert Mt.power_cost(rho, np.full(4, 9.0), np.full(4, 10.0), np.array([2.0, 0.0]), valid, 1.0, 0.5) == \
        (2 * 1.0 + 2 * 10.0 + 2 * 0.5 * 2.0) * 0.5
    q = np.array([[0.0, 10.0]])
    tau = Mt.wall_shear_pa(q, np.array([0.3, 0.3]), np.array([100.0, 100.0]))
    assert tau[0, 0] == 0.0 and tau[0, 1] > 0
    assert Mt.water_cost(q, [0.3, 0.3], [100.0, 100.0], [0.0, tau[0, 1]]) == 0.0
    assert np.isclose(Mt.water_cost(q, [0.3, 0.3], [100.0, 100.0], [0.0, 0.0]), tau[0, 1])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"{n}: pass")
