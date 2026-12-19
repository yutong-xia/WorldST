"""Binary switching commands and their native-step events. Pure numpy.

A command is int8 (windows, units): 0 keeps the unit's baseline status in that decision window, 1 takes it out of
service. A run of 1s over windows w0..w1-1 takes the unit out at the first native step of w0 and restores it at the first
native step of w1, i.e. at native steps root + w0 * spd and root + w1 * spd (spd = native steps per decision). A run that
reaches the last window is restored after the branch horizon, which is not simulated.

Frame convention shared by both domains: an event applied at native step s first shows in frame s + 1, and the root
frame r is the last frame before the first action. Power: frame f is the Grid2Op observation after f steps. Water: frame
f is the EPANET report at time (f - 1) x 900 s, whose hydraulics already use the controls applied at that time.
"""
from __future__ import annotations

from typing import Any

import numpy as np

KEEP = 0
OUT = 1


def validate_command(command: np.ndarray) -> np.ndarray:
    command = np.asarray(command)
    if command.ndim != 2:
        raise ValueError(f"a command is (windows, units), got shape {command.shape}")
    if not np.isin(command, (KEEP, OUT)).all():
        raise ValueError("command entries must be 0 (baseline status) or 1 (out of service)")
    return command.astype(np.int8)


def make_command(n_windows: int, n_units: int, holds: list[tuple[int, int, int]]) -> np.ndarray:
    """Command from (unit, w0, w1) holds: the unit is out over windows w0..w1-1."""
    cmd = np.zeros((n_windows, n_units), dtype=np.int8)
    for unit, w0, w1 in holds:
        if not 0 <= w0 < w1 <= n_windows:
            raise ValueError(f"hold {(unit, w0, w1)} outside {n_windows} windows")
        cmd[w0:w1, unit] = OUT
    return cmd


def runs(command: np.ndarray) -> list[tuple[int, int, int]]:
    """(unit, w0, w1) for every maximal run of 1s, sorted by unit then start."""
    cmd = validate_command(command)
    out = []
    for u in range(cmd.shape[1]):
        col = np.concatenate([[0], cmd[:, u], [0]]).astype(np.int8)
        d = np.diff(col)
        for w0, w1 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            out.append((u, int(w0), int(w1)))
    return out


def events(command: np.ndarray, root_step: int, spd: int) -> dict[int, list[tuple[int, int]]]:
    """Native step -> [(unit, -1 out | +1 restore)], restorations after the last window omitted."""
    cmd = validate_command(command)
    n_w = cmd.shape[0]
    ev: dict[int, list[tuple[int, int]]] = {}
    for u, w0, w1 in runs(cmd):
        ev.setdefault(root_step + w0 * spd, []).append((u, -1))
        if w1 < n_w:
            ev.setdefault(root_step + w1 * spd, []).append((u, +1))
    return {s: sorted(v) for s, v in sorted(ev.items())}


def max_changes_per_step(command: np.ndarray) -> int:
    """Largest number of unit status changes the command makes at one native step (restorations within the horizon)."""
    ev = events(command, 0, 1)
    return max((len(v) for v in ev.values()), default=0)


def min_gap_steps(command: np.ndarray, spd: int) -> int | None:
    """Shortest interval in native steps between two status changes of the same unit (None if no unit changes twice)."""
    gaps = []
    by_unit: dict[int, list[int]] = {}
    for step, lst in events(command, 0, spd).items():
        for u, _ in lst:
            by_unit.setdefault(u, []).append(step)
    for steps in by_unit.values():
        gaps += [b - a for a, b in zip(steps, steps[1:])]
    return min(gaps) if gaps else None


def static_legality(command: np.ndarray, spd: int, max_status_changed: int | None,
                    cooldown_steps: int | None) -> list[str]:
    """Reasons a command breaks the configured operating rules before any simulation ([] = legal).
    Grid2Op: after a line status change the line's cooldown counter reads NB_TIMESTEP_COOLDOWN_LINE and falls by one
    per step; a change is legal only when it reads 0, i.e. at least cooldown + 1 steps after the previous change of
    that line."""
    reasons = []
    if max_status_changed is not None and max_changes_per_step(command) > max_status_changed:
        reasons.append(f"status_changes_per_step>{max_status_changed}")
    gap = min_gap_steps(command, spd)
    if cooldown_steps is not None and gap is not None and gap < cooldown_steps + 1:
        reasons.append(f"restore_in_cooldown(gap={gap}<{cooldown_steps + 1})")
    return reasons


def extent_and_duration(command: np.ndarray) -> tuple[int, int, int]:
    """(m units changed, d = longest per-unit count of out windows, budget B = unit-decisions out)."""
    out = validate_command(command) == OUT
    return int(out.any(axis=0).sum()), int(out.sum(axis=0).max(initial=0)), int(out.sum())


def first_divergence(command: np.ndarray) -> int | None:
    rows = np.nonzero((validate_command(command) == OUT).any(axis=1))[0]
    return int(rows[0]) if rows.size else None


def last_held_end(command: np.ndarray) -> int | None:
    """e = one past the last out window (decisions e+1..H are the post-action period); None for no action."""
    rows = np.nonzero((validate_command(command) == OUT).any(axis=1))[0]
    return int(rows[-1]) + 1 if rows.size else None


def summary(command: np.ndarray, spd: int) -> dict[str, Any]:
    m, d, budget = extent_and_duration(command)
    return {"m": m, "d": d, "budget": budget, "changed_units": [int(u) for u in np.nonzero(
        (validate_command(command) == OUT).any(axis=0))[0]], "runs": [list(r) for r in runs(command)],
            "divergence_decision": first_divergence(command), "last_held_end": last_held_end(command),
            "max_changes_per_step": max_changes_per_step(command), "min_gap_steps": min_gap_steps(command, spd)}
