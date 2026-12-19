"""Known-answer tests on synthetic inputs: per-day evaluation, predictor checks, strict JSON, Interact
connectivity and failure routing, controller names, the traffic Interact's reset and snapshot restore, the Record check, atomic
replay writes, run fingerprints and the serial fallback of the pool (numpy, pyyaml).

    PYTHONPATH=src python -m pytest tests/test_robust.py
"""
import json
import multiprocessing
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest

from worldst import common
from worldst import evaluate as Ev
from worldst import metrics as Mt
from worldst.data import BranchPoint, Day, days
from worldst.predictors import Persistence
from worldst.switching import checks as Ck
from worldst.switching import interact as SE
from worldst.switching import store as S
from worldst.traffic import interact as TE
from worldst.traffic import planner as PL

SPD, NSTEP, P = 2, 16, 3
STEP = 130


# ------------------------------------------------------------------------------------- synthetic water days


def water_cfg(**kw):
    raw = {"subset": "WorldST-X", "domain": "water", "decision_frames": SPD, "n_steps": NSTEP, "effect_tau": 0.05,
           "primary_effect_step": 2, "rollout_kinds": ["candidate", "singleton"], "rollout_groups": ["duration"],
           "cost_decisions": NSTEP, "degenerate_floor": 0.0, "ranking_tasks": [["location", "rank", "rank_set_id"]],
           "set_size": 3, "pipe_index": None, "tau_cond_pa": [0.0] * P}
    return Mt.MetricConfig({**raw, **kw})


def write_water_day(out, seed, rng):
    ddir = Path(out) / f"day_{seed}"
    frames = np.arange(1, 200)
    base = {"frame_t": frames, "flow_lps": rng.normal(size=(len(frames), P)), "link_status": np.ones((len(frames), P), np.int8)}
    ids = []
    for i in range(3):
        rid = f"d{seed}_r0_low_{STEP}__dur_{i}"
        ids.append(rid)
        arr = {"frame_t": frames, "flow_lps": base["flow_lps"] + rng.normal(scale=2.0, size=(len(frames), P)),
               "valid": np.ones(len(frames), bool)}
        cmd = np.zeros((NSTEP, P), np.int8)
        cmd[:i + 1, i % P] = 1
        meta = {"replay_id": rid, "day_seed": seed, "domain": "water", "kind": "candidate", "root_id": f"d{seed}_r0_low_{STEP}",
                "outcome": {"class": "complete"}, "action_meta": {"candidate_type": "duration", "rank_set_id": "s"},
                "recipe": {"command": cmd.tolist()}}
        S.write_replay(ddir, arr, meta)
    S.write_replay(ddir, base, {"replay_id": "baseline", "day_seed": seed, "domain": "water", "kind": "baseline",
                                "outcome": {"class": "complete"}})
    doc = {"subset": "WorldST-X", "domain": "water", "status": "complete", "day": {"seed": seed, "role": "val"}, "replay_ids": ["baseline"] + ids,
           "roots": [{"root_id": f"d{seed}_r0_low_{STEP}", "step": STEP}],
           "network": {"static": {"diameter_m": [0.3] * P, "roughness": [100.0] * P}}}
    (ddir / "day.json").write_text(json.dumps(doc))


class Reuse:
    """Persistence that returns the same buffer on every call, as a model with a preallocated output would."""

    def __init__(self):
        self.buf = None

    def predict(self, history, plans):
        last = history["flow_lps"][-1]
        shape = (plans.shape[0], plans.shape[1], last.shape[0])
        if self.buf is None or self.buf.shape != shape:
            self.buf = np.empty(shape)
        self.buf[:] = last
        return {"flow_lps": self.buf}


@pytest.fixture()
def water_out():
    with tempfile.TemporaryDirectory() as tmp:
        rng = np.random.default_rng(3)
        for seed in (1, 2, 3):
            write_water_day(tmp, seed, rng)
        yield tmp


def test_per_day_evaluation_equals_the_stacked_computation(water_out):
    cfg = water_cfg()
    dl = days(water_out)
    got = Ev.evaluate(dl, Reuse(), cfg)
    # reference: stack every branch of every day, then score once
    ys, yh, y0, y0h, bp_of, ok = [], [], [], [], [], []
    for d in days(water_out):
        for bp in d.branch_points():
            hist, rows, metas = Ev.bp_inputs(bp, "water", SPD)
            truth = np.stack([bp.future(bp.reference, "flow_lps")] + [bp.future(a, "flow_lps") for a in rows])
            pred = np.broadcast_to(hist["flow_lps"][-1], truth.shape)
            y0.append(truth[0]); y0h.append(pred[0]); ys.extend(truth[1:]); yh.extend(pred[1:])
            bp_of.extend([len(y0) - 1] * len(rows)); ok.extend([np.ones(SPD * NSTEP, bool)] * len(rows))
    ys, yh, y0, y0h, ok = (np.stack(a) for a in (ys, yh, y0, y0h, ok))
    mae = Mt.state_mae(yh, ys, SPD, NSTEP, ok)
    sums = Mt.response_sums(yh, ys, y0h, y0, np.asarray(bp_of), SPD, NSTEP, None, ok)
    value, cov = Mt.enmae(sums, Mt.eligible_switch(sums, 0.05), 2)
    assert got["branches"] == 9 and got["days"] == 3
    assert got["MAE_1:16"] == float(mae.mean()) and got["ENMAE@2"] == value and got["ENMAE@2_coverage"] == cov
    assert got["ENMAE@2_n_eligible"] == int(Mt.eligible_switch(sums, 0.05)[:, 1].sum())
    assert all(d._base is None for d in dl)                  # every day's baseline was released
    json.dumps(got, allow_nan=False)


def test_a_predictor_reusing_its_buffer_cannot_change_earlier_predictions(water_out):
    cfg = water_cfg()
    assert Ev.evaluate(days(water_out), Reuse(), cfg) == Ev.evaluate(days(water_out), Persistence(), cfg)
    x = np.zeros((2, 4, 3))
    y = Ev.state({"flow_lps": x}, "water")
    x[:] = 7
    assert y.max() == 0 and not np.shares_memory(y, x)


def test_cost_decisions_other_than_the_supported_one_is_refused(water_out):
    with pytest.raises(ValueError, match="cost_decisions"):
        Ev.evaluate(days(water_out), "truth", water_cfg(cost_decisions=8))


def test_predictor_output_is_checked_for_shape_and_finiteness(water_out):
    class Bad:
        def __init__(self, f):
            self.f = f

        def predict(self, history, plans):
            return {"flow_lps": self.f(np.zeros((plans.shape[0], plans.shape[1], P)))}
    cfg = water_cfg()
    with pytest.raises(ValueError, match="shape"):
        Ev.evaluate(days(water_out), Bad(lambda x: x[:, :, :1]), cfg)           # would broadcast
    with pytest.raises(ValueError, match="shape"):
        Ev.evaluate(days(water_out), Bad(lambda x: x[:, :5]), cfg)
    with pytest.raises(ValueError, match="non-finite"):
        Ev.evaluate(days(water_out), Bad(lambda x: x + np.nan), cfg)
    with pytest.raises(ValueError, match="returned no"):
        Ev.evaluate(days(water_out), types.SimpleNamespace(predict=lambda h, p: {}), cfg)


def test_metrics_refuse_broadcasting_and_non_finite_values():
    y = np.ones((2, 4, 3))
    with pytest.raises(ValueError):
        Mt.state_mae(np.ones((2, 4, 1)), y, 2, 2)
    bad = y.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        Mt.state_mae(bad, y, 2, 2)
    assert Mt.state_mae(bad, y, 2, 2, np.array([[False, True, True, True], [True] * 4])).shape == (2,)
    with pytest.raises(ValueError):
        Mt.response_sums(y, y, np.ones((1, 4, 1)), np.ones((1, 4, 3)), np.zeros(2, int), 2, 2)


def test_undefined_metrics_are_null_in_strict_json():
    out = Ev.json_safe({"a": float("nan"), "r": {"x": float("inf"), "y": 1.0}, "n": 0})
    assert json.dumps(out, allow_nan=False) == '{"a": null, "r": {"x": null, "y": 1.0}, "n": 0}'
    cfg = water_cfg(ranking_tasks=[["location", "rank", "rank_set_id"]])
    meta = [{"kind": "candidate", "action_meta": {"candidate_type": "rank", "rank_set_id": "s"}, "outcome": {"class": "invalid"}}
            for _ in range(3)]
    r = Mt.ranking(meta, np.zeros(3), np.zeros(3), cfg)["location"]
    assert r["nregret"] is None and r["nregret_n"] == 0 and r["n_usable"] == 0


# ------------------------------------------------------------------------------------------------ data.py


def test_branch_refuses_a_replay_of_another_branch_point_and_release_drops_the_baseline(water_out):
    d = days(water_out)[0]
    bp = next(d.branch_points())
    assert bp.branch(bp.branch_ids[0])[1]["kind"] == "candidate"
    for bad in ("baseline", "d2_r0_low_130__dur_0", "nope"):
        with pytest.raises(ValueError, match="not a replay of branch point"):
            bp.branch(bad)
        with pytest.raises(ValueError):
            bp.response(bad, "flow_lps")
    assert d._base is not None
    d.release()
    assert d._base is None and "frame_t" in d.baseline()


# --------------------------------------------------------------------------------------- switching Interact


class StubWorld:
    def __init__(self, domain, spd=2, n=3, valid_after=None):
        self.domain, self.spd, self.n = domain, spd, n
        self.calls = []

    def row(self, f):
        return f if self.domain == "power" else f - 1

    def connected(self, out):
        self.calls.append(set(out))
        return True


def episode(domain, pair=(0, 1), r=10):
    return SE.Episode(StubWorld(domain), {}, {}, {"step": r, "root_id": "x"}, pair)


def status_arr(domain, units_out, rows=60, n=3):
    key = "line_status" if domain == "power" else "link_status"
    st = np.ones((rows, n), np.int8)
    st[:, list(units_out)] = 0
    arr = {key: st, "valid": np.ones(rows, bool)}
    if domain == "power":
        arr.update(cooldown_line=np.zeros((rows, n), int), next_maintenance=np.full((rows, n), -1),
                   duration_maintenance=np.zeros((rows, n), int))
    return arr


@pytest.mark.parametrize("domain", ["power", "water"])
def test_a_started_unit_still_out_after_its_window_counts_as_out(domain):
    ep = episode(domain)
    arr = status_arr(domain, [0])
    k = 5                                                         # unit 0 started at 0: its window 0..3 has ended
    ep.candidates(k, {0: 0}, arr)
    assert ep.w.calls and all(0 in c for c in ep.w.calls)
    ep.w.calls.clear()
    ep.candidates(2, {0: 0}, arr)                                 # inside its window: covered by `active`, which ends
    late = [c for c in ep.w.calls if 0 not in c]                  # with the window, so a later decision may be without
    assert late


def test_water_links_closed_in_the_observed_state_enter_the_connectivity_check():
    ep = episode("water")
    arr = status_arr("water", [2])                                # a link outside the pair is closed
    assert ep.candidates(0, {}, arr)
    assert all(2 in c for c in ep.w.calls)
    ep2 = episode("power")
    assert ep2.candidates(0, {}, status_arr("power", [2]))
    assert all(2 in c for c in ep2.w.calls)


class FailingWorld(StubWorld):
    def __init__(self, fail_at):
        super().__init__("water")
        self.fail_at = fail_at

    def n_steps(self, base):
        return 80

    def history(self, arr, cmd, r):
        return {}

    def replay(self, day, cmd, required=False):
        return {"arrays": status_arr("water", [], 80), "outcome": {"class": "complete"}}

    def true_cost(self, arr, base, r):
        if self.fail_at == "cost":
            raise SE.InvalidReplay("invalid water frame in the cost window")
        return 1.0


def run_failing(fail_at, controller):
    w = FailingWorld(fail_at)
    base = status_arr("water", [], 80)
    ep = SE.Episode(w, {}, base, {"step": 10, "root_id": "x"}, (0, 1))
    return ep.run(controller)


def test_invalid_replay_from_choose_and_from_the_cost_is_a_failure_record():
    class Raises:
        def choose(self, ep, k, cands, history):
            raise SE.InvalidReplay("non-finite predicted cost")
    rec = run_failing("choose", Raises())
    assert rec["failure"] == "non-finite predicted cost" and rec["cost"] is None and rec["held_frames"] is None
    rec = run_failing("cost", SE.FirstLegal())
    assert rec["failure"] == "invalid water frame in the cost window" and rec["cost"] is None
    rec = run_failing("none", SE.FirstLegal())
    assert rec["failure"] is None and rec["cost"] == 1.0 and rec["both_started"]


# ------------------------------------------------------------------------------------ traffic planner, Interact


def test_planner_refuses_non_finite_candidate_costs():
    ep = types.SimpleNamespace(decision=0)
    ctx = {"candidates": lambda e: (np.zeros((3, 1, 1)), [{}] * 3)}
    with pytest.raises(ValueError, match="finite"):
        PL.Planner("p", lambda e, c: np.array([1.0, np.nan, 0.5])).decide(ep, ctx)
    with pytest.raises(ValueError, match="finite"):
        PL.Planner("p", lambda e, c: np.array([1.0, 2.0])).decide(ep, ctx)
    row = PL.Planner("p", lambda e, c: np.array([1.0, 0.0, 0.5])).decide(ep, ctx)
    assert row.shape == (1,)


def test_controller_names_are_validated_per_domain(tmp_path, monkeypatch, capsys):
    from worldst import interact as Interact
    for domain, bad in (("power", "simulator"), ("water", "fixed_time"), ("traffic", "first_legal")):
        cfg = tmp_path / f"{domain}.yaml"
        cfg.write_text(f"domain: {domain}\n")
        monkeypatch.setattr(sys, "argv", ["interact", "--config", str(cfg), "--day-dir", "x", "--controller", bad])
        with pytest.raises(SystemExit) as e:
            Interact.main()
        assert "valid names" in str(e.value) and all(n in str(e.value) for n in Interact.CONTROLLERS[domain])


class FakeEngine:
    def __init__(self, fail_after=None):
        self.loads, self.nexts, self.fail_after, self.snap = 0, 0, fail_after, 0

    def snapshot(self):
        return "snap"

    def load(self, snap):
        assert snap == "snap"
        self.loads += 1

    def get_current_time(self):
        return 0

    def get_vehicles(self):
        return []

    def get_vehicle_count(self):
        return 0

    def get_lane_vehicle_count(self):
        return {}

    get_lane_waiting_vehicle_count = get_lane_vehicle_count

    def set_tl_phase(self, node, phase):
        pass

    def next_step(self):
        self.nexts += 1
        if self.fail_after is not None and self.nexts > self.fail_after:
            raise RuntimeError("engine failure")


def fake_episode(monkeypatch, root=900, **kw):
    net = types.SimpleNamespace(n=0, nodes=[], incoming=[])
    clock = types.SimpleNamespace(width=10, decision_seconds=30, observe_seconds=10, cycle=(1,))
    monkeypatch.setitem(sys.modules, "cityflow", types.SimpleNamespace(Engine=lambda cfg, thread_num=1: FakeEngine(**kw)))
    monkeypatch.setattr(TE, "fixed_phase_at", lambda *a: 1)
    monkeypatch.setattr(TE, "window_phases", lambda row, t, cycle, width, dec: np.zeros((dec, 0), np.int8))
    return TE.Episode("cfg", net, clock, root)


def test_traffic_episode_reset_starts_from_a_clean_state(monkeypatch):
    ep = fake_episode(monkeypatch).reset()
    assert ep.step == 900 and len(ep.frame_t) == 90
    ep.act(np.zeros(0, np.int8))
    assert ep.step == 930 and len(ep.rows) == 1
    ep.reset()                                                    # back to the state right after construction
    assert ep.step == 900 and len(ep.frame_t) == 90 and len(ep.lanes) == 90 and ep.rows == [] and ep.cost_frames == []


def test_snapshot_costs_restores_the_engine_even_when_a_candidate_fails(monkeypatch):
    ep = fake_episode(monkeypatch).reset()
    ep.engine.nexts, ep.engine.loads = 0, 0
    ep.engine.fail_after = 30                                     # the second candidate (30 s windows) fails
    monkeypatch.setattr(TE.Episode, "fingerprint", lambda self: "fp")
    with pytest.raises(RuntimeError, match="engine failure"):
        ep.snapshot_costs(np.zeros((3, 1, 0), np.int8), 1)
    assert ep.engine.loads == 3                                   # load before candidates 1 and 2, and the restore
    ep.engine.fail_after = None
    assert ep.snapshot_costs(np.zeros((3, 1, 0), np.int8), 1).shape == (3,)


# ------------------------------------------------------------------------------- Record check, stores


def power_day(tmp, policies, bad=None):
    ddir = Path(tmp) / "day_7"
    n_steps, units = 20, 3
    ft = np.arange(n_steps + 1)
    base = {"frame_t": ft, "rho_pct": np.zeros((n_steps + 1, units)), "valid": np.ones(n_steps + 1, bool),
            "served_load_mw": np.ones(n_steps + 1)}
    S.write_replay(ddir, base, {"replay_id": "baseline", "day_seed": 7, "domain": "power", "kind": "baseline",
                                "outcome": {"class": "complete"}})
    for p in policies:
        cmd = np.zeros((n_steps, units), np.int8)
        holds = []
        if p != "no_action":
            cmd[4:8, 1] = 1
            holds = [[1, 4, 8]]
        arr = {**base, "command_step": cmd}
        if bad == "frames":
            arr["frame_t"] = ft[:-1]
        S.write_replay(ddir, arr, {"replay_id": f"behaviour_{p}", "day_seed": 7, "domain": "power", "kind": "behaviour",
                                   "policy": p, "holds": holds, "log": [], "outcome": {"class": "complete"}})
    (ddir / "day.json").write_text(json.dumps({"domain": "power", "status": "complete", "day": {"seed": 7, "role": "val"},
                                               "replay_ids": ["baseline"], "repeats_included": False,
                                               "network": {"unit_names": ["a", "b", "c"]}}))
    return ddir


POWER = ("no_action", "random", "security_aware", "low_demand")


def test_record_check_needs_all_four_trajectories_on_the_complete_grid(tmp_path):
    ddir = power_day(tmp_path / "a", POWER)
    res = Ck.run_checks(ddir)
    assert res["pass"] and res["checks"]["record"]["n"] == 4
    res = Ck.run_checks(power_day(tmp_path / "b", POWER[:3]))
    assert not res["pass"] and not res["checks"]["record"]["pass"]
    assert res["checks"]["record"]["items"][0]["replay_id"] == "behaviour_low_demand"
    assert not Ck.run_checks(power_day(tmp_path / "c", POWER, bad="frames"))["pass"]
    none = Ck.run_checks(power_day(tmp_path / "d", ()))
    assert none["pass"] and "not included" in none["checks"]["record"]["status"]
    assert not Ck.run_checks(power_day(tmp_path / "e", ()), require_record=True)["pass"]
    cmd = ddir / "replays" / "behaviour_random.npz"             # a command that does not follow its holds
    arr = dict(np.load(cmd))
    arr["command_step"][0, 0] = 1
    np.savez_compressed(cmd, **arr)
    assert not Ck.run_checks(ddir)["checks"]["record"]["pass"]


def test_replay_pair_is_written_atomically_and_the_index_path_is_posix(tmp_path):
    ddir = tmp_path / "out" / "day_1"
    meta = {"replay_id": "r", "day_seed": 1, "kind": "x", "bad": object()}
    with pytest.raises(TypeError):
        S.write_replay(ddir, {"a": np.arange(3)}, meta)
    assert sorted(p.name for p in (ddir / "replays").iterdir()) == [] and not S.replay_done(ddir, "r")
    npz, js = S.replay_paths(ddir, "r")
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(b"orphan from a crash between the two renames")
    S.write_replay(ddir, {"a": np.arange(3)}, {"replay_id": "r", "day_seed": 1, "kind": "x"})
    assert S.replay_done(ddir, "r") and np.array_equal(S.read_replay(ddir, "r")[0]["a"], np.arange(3))
    with pytest.raises(FileExistsError):
        S.write_replay(ddir, {"a": np.arange(3)}, {"replay_id": "r", "day_seed": 1, "kind": "x"})
    row = next(iter(__import__("csv").DictReader(open(S.write_index(tmp_path / "out")))))
    assert row["npz"] == (tmp_path / "out" / "day_1" / "replays" / "r.npz").as_posix() and "\\" not in row["npz"]


def test_run_fingerprint_refuses_a_changed_configuration_or_baseline(tmp_path):
    cfg = {"_dir": "x", "subset": "s", "generation": {"pool_stall_seconds": 5, "branch_mode": "full"},
           "days": [{"seed": 1, "role": "train"}, {"seed": 2, "role": "val"}]}
    a = common.config_fingerprint(cfg, 1, b"loc")
    assert a == common.config_fingerprint({**cfg, "_dir": "y", "days": cfg["days"][:1],
                                           "generation": {"pool_stall_seconds": 9, "branch_mode": "full"}}, 1, b"loc")
    assert a != common.config_fingerprint({**cfg, "subset": "t"}, 1, b"loc") != common.config_fingerprint(cfg, 1, b"other")
    assert a != common.config_fingerprint(cfg, 2, b"loc")
    common.check_run_fingerprint(tmp_path, config_sha256=a)
    common.check_run_fingerprint(tmp_path, config_sha256=a)                         # the same run resumes
    common.check_run_fingerprint(tmp_path, baseline_sha256="b1")
    with pytest.raises(SystemExit, match="config_sha256"):
        common.check_run_fingerprint(tmp_path, config_sha256="other")
    with pytest.raises(SystemExit, match="baseline_sha256"):
        common.check_run_fingerprint(tmp_path, baseline_sha256="b2")
    assert json.loads((tmp_path / common.RUN_FINGERPRINT).read_text()) == {"config_sha256": a, "baseline_sha256": "b1"}
    x = {"p": np.arange(4.0)}
    assert common.arrays_fingerprint(x) == common.arrays_fingerprint({"p": np.arange(4.0)}) != \
        common.arrays_fingerprint({"p": np.arange(4.0) + 1})


def test_pool_runs_serially_where_fork_is_missing(monkeypatch):
    monkeypatch.setattr(multiprocessing, "get_all_start_methods", lambda: ["spawn"])
    done = []
    common.run_pool(lambda x: x * 2, [1, 2, 3], 4, done.append, 5)
    assert done == [2, 4, 6]
