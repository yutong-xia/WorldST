"""Plan commands and designs (numpy only): fixed-cycle plans, switching events, legality and deterministic designs.

    PYTHONPATH=src python -m pytest tests/test_design.py   (or: PYTHONPATH=src python tests/test_design.py)
"""
import numpy as np

from worldst.switching import plan as SP
from worldst.switching.network import build_unit_graph, keeps_connected
from worldst.traffic import design as TD
from worldst.traffic import plan as TP


def test_traffic_plan_follows_the_cycle_outside_holds():
    cmd = np.full((4, 2), -1, np.int8)
    cmd[1, 0] = 6
    plan = TP.compile_plan(cmd, 60, 240, (1, 2, 3, 4), 30)
    assert plan[:60].tolist() == TP.fixed_plan(60, 2, (1, 2, 3, 4), 30).tolist()
    assert set(plan[90:120, 0]) == {6} and plan[90, 1] == TP.fixed_phase_at(90, (1, 2, 3, 4), 30)
    assert plan[120, 0] == TP.fixed_phase_at(120, (1, 2, 3, 4), 30)       # the cycle resumes on absolute time
    per_entry = TP.fixed_phases(0, 245, (0, 1, 2, 3, 4, 5, 6, 7, 8), (5,) + (30,) * 8)
    assert per_entry[:5].tolist() == [0] * 5 and per_entry[5] == 1 and per_entry[-1] == 8


def test_switching_events_and_cooldown_rule():
    cmd = SP.make_command(4, 3, [(0, 0, 2), (2, 1, 4)])
    assert SP.events(cmd, 100, 4) == {100: [(0, -1)], 104: [(2, -1)], 108: [(0, 1)]}
    assert SP.static_legality(SP.make_command(4, 1, [(0, 0, 1)]), 1, 8, 3) == ["restore_in_cooldown(gap=1<4)"]
    assert SP.static_legality(SP.make_command(4, 1, [(0, 0, 1)]), 4, 8, 3) == []


def test_connectivity():
    g = build_unit_graph("power", ["a", "b", "c"], ["s0", "s1", "s2"], np.array([[0, 1], [1, 2], [2, 0]]))
    assert keeps_connected(g, [0]) and not keeps_connected(g, [0, 1])


def test_traffic_design_is_a_function_of_the_seed():
    def draw():
        rng = np.random.default_rng([9401, 0, TD.DESIGN_PURPOSE])
        cands = TD.build_candidates(rng, list(range(10)), 126000, "r", np.zeros((16, 8)), 0, 16, 16,
                                    (1, 2, 3, 4), 30, 30, 0.3)
        return [c.command.tolist() for c in cands]
    a, b = draw(), draw()
    assert a == b and len(a) == 16


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for n, f in tests:
        f()
        print(f"{n}: pass")
