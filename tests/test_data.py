"""Known-answer tests of the traffic alignment in `worldst.data` on synthetic arrays (numpy only).

    PYTHONPATH=src python -m pytest tests/test_data.py   (or: PYTHONPATH=src python tests/test_data.py)

A baseline records from second 0 and a branch from its history start a = step - 3 frames, as the generator writes them.
The per-second phase of second s is s, and each counter counts the seconds since its replay's log start, so the aligned
values are known exactly.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from worldst.data import BranchPoint, Day

OBS, STEP, TOTAL, N = 10, 100, 600, 4


def replay(a):
    ft = np.arange(a + OBS, TOTAL + 1, OBS)
    sec = np.arange(a + 1, TOTAL + 1)
    return {"frame_t": ft,
            "lane_count": np.repeat(ft[:, None], N, axis=1).astype(np.int16),
            "phase_applied_1s": np.repeat(sec[:, None], N, axis=1).astype(np.int64),
            "cost_entered_cum": (ft - a).astype(np.float32),
            "dep_id": np.array([f"v{i}" for i in range(7)]), "dep_entry": np.array([0, 5, 100, 101, 250, 600, 700]),
            "dep_route": np.array([f"r{i}" for i in range(7)]),
            "hash_steps": np.arange(len(ft)), "action_command": np.zeros((len(ft), N), np.int8)}


def branch_point(tmp):
    (Path(tmp) / "day.json").write_text(json.dumps({"clock": {"observe_seconds": OBS}, "day_seed": 1, "role": "train",
                                                    "replay_ids": [], "roots": []}))
    day = Day(tmp)
    return BranchPoint(day, {"root_id": "d1_r0", "step": STEP}, replay(0), [])


def test_per_second_rows_follow_the_frame_end():
    with tempfile.TemporaryDirectory() as tmp:
        bp = branch_point(tmp)
        br = replay(STEP - 3 * OBS)
        want = bp.future_frames()
        assert np.array_equal(bp.future(bp.reference, "phase_applied_1s")[:, 0], want)
        assert np.array_equal(bp.future(br, "phase_applied_1s")[:, 0], want)
        assert np.array_equal(bp.history(br, "phase_applied_1s")[:, 0], br["frame_t"][br["frame_t"] <= STEP])
        assert np.array_equal(bp.history(bp.reference, "phase_applied_1s")[-3:],
                              bp.history(br, "phase_applied_1s"))
        assert np.array_equal(bp.seconds(br, "phase_applied_1s", STEP + 1, STEP + 30)[:, 0], np.arange(101, 131))
        # frame arrays are unchanged
        assert np.array_equal(bp.future(br, "lane_count"), bp.future(bp.reference, "lane_count"))


def test_cumulative_counters_count_from_the_branch_point():
    with tempfile.TemporaryDirectory() as tmp:
        bp = branch_point(tmp)
        br = replay(STEP - 3 * OBS)
        want = (bp.future_frames() - STEP).astype(np.float64)
        assert np.array_equal(bp.future(bp.reference, "cost_entered_cum"), want)
        assert np.array_equal(bp.future(br, "cost_entered_cum"), want)
        assert np.array_equal(bp.history(br, "cost_entered_cum"), bp.history(bp.reference, "cost_entered_cum")[-3:])


def test_rows_outside_the_record_are_refused():
    with tempfile.TemporaryDirectory() as tmp:
        bp = branch_point(tmp)
        br = replay(STEP - 3 * OBS)
        for call in (lambda: bp.seconds(br, "phase_applied_1s", STEP - 3 * OBS, STEP),
                     lambda: bp.seconds(br, "lane_count", STEP, STEP + 1)):
            try:
                call()
            except ValueError:
                continue
            raise AssertionError("expected a ValueError")
        short = dict(br, phase_applied_1s=br["phase_applied_1s"][:-1])
        try:
            bp.future(short, "phase_applied_1s")
        except ValueError:
            return
        raise AssertionError("expected a ValueError")


def test_event_arrays_are_refused_by_the_frame_accessors():
    with tempfile.TemporaryDirectory() as tmp:
        bp = branch_point(tmp)
        br = replay(STEP - 3 * OBS)
        for key in ("dep_id", "dep_entry", "dep_route", "hash_steps", "action_command"):
            for call in (lambda: bp.future(br, key), lambda: bp.history(br, key)):
                try:
                    call()
                except ValueError:
                    continue
                raise AssertionError(f"{key}: expected a ValueError")
        short = dict(br, other=np.arange(5))          # an array of another length is not a frame array either
        try:
            bp.future(short, "other")
        except ValueError:
            return
        raise AssertionError("expected a ValueError")


def test_departures_are_the_entries_in_the_half_open_interval():
    with tempfile.TemporaryDirectory() as tmp:
        bp = branch_point(tmp)
        br = replay(STEP - 3 * OBS)
        got = bp.departures(br, 100, 600)
        assert got == {"v3": (101, "r3"), "v4": (250, "r4"), "v5": (600, "r5")}      # (100, 600]: 100 itself is out
        assert bp.departures(br, 700, 800) == {} and bp.departures(br, -1, 0) == {"v0": (0, "r0")}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
