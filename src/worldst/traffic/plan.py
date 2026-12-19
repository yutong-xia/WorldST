"""Action commands and per-second phase plans. Pure numpy; no simulator import.

An action command is an int8 array (windows, nodes): -1 follows the fixed cycle during that 30 s window,
1..8 holds that phase for the whole window. The fixed cycle is a function of absolute simulation time, so a
`-1` window after a hold returns to the phase the cycle has at that time and does not restart the cycle.
Phase 0 is never held; it is written only when the fixed cycle itself contains it.

The cycle width is an int (every cycle entry lasts that many seconds; WorldST-T16: phases 1-4 at 30 s) or a sequence
with one duration per cycle entry (WorldST-T196: phase 0 at 5 s, phases 1-8 at 30 s, a 245 s period), in which case the
per-second phase is the repeated schedule indexed by absolute second.
"""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

FOLLOW_CYCLE = -1
LEGAL_PHASES = tuple(range(1, 9))


Width = Union[int, Sequence[int]]


def phase_schedule(cycle: Sequence[int], width: Width) -> np.ndarray | None:
    """Per-second phase over one cycle period for per-entry durations; None for one common int width."""
    if isinstance(width, (int, np.integer)):
        return None
    w = [int(v) for v in width]
    if len(w) != len(cycle) or min(w) < 1:
        raise ValueError(f"cycle widths {w} must give one positive duration per cycle entry {list(cycle)}")
    return np.repeat(np.asarray(cycle, dtype=np.int8), w)


def windows_aligned(width: Width, decision_seconds: int) -> bool:
    """True when every decision window lies inside one cycle entry (int width, a multiple of the decision interval)."""
    return isinstance(width, (int, np.integer)) and width % decision_seconds == 0


def fixed_phases(start: int, stop: int, cycle: Sequence[int], width: Width) -> np.ndarray:
    """Fixed-cycle phase at each absolute second in [start, stop), shape (stop-start,)."""
    steps = np.arange(start, stop, dtype=np.int64)
    schedule = phase_schedule(cycle, width)
    if schedule is None:
        return np.asarray(cycle, dtype=np.int8)[(steps // width) % len(cycle)]
    return schedule[steps % schedule.shape[0]]


def fixed_phase_at(step: int, cycle: Sequence[int], width: Width) -> int:
    schedule = phase_schedule(cycle, width)
    if schedule is None:
        return int(cycle[(step // width) % len(cycle)])
    return int(schedule[step % schedule.shape[0]])


def fixed_phase_set(start: int, stop: int, cycle: Sequence[int], width: Width) -> set[int]:
    """Phases the fixed cycle shows at any second of [start, stop)."""
    return {int(p) for p in np.unique(fixed_phases(start, stop, cycle, width))}


def fixed_plan(total_steps: int, n_nodes: int, cycle: Sequence[int], width: Width) -> np.ndarray:
    """Fixed-time plan, shape (total_steps, n_nodes), int8."""
    return np.repeat(fixed_phases(0, total_steps, cycle, width)[:, None], n_nodes, axis=1)


def validate_command(command: np.ndarray) -> np.ndarray:
    command = np.asarray(command)
    if command.ndim != 2:
        raise ValueError(f"an action command is (windows, nodes), got shape {command.shape}")
    if not np.all((command == FOLLOW_CYCLE) | np.isin(command, LEGAL_PHASES)):
        raise ValueError("command entries must be -1 or a phase in 1..8 (phase 0 is not used)")
    return command.astype(np.int8)


def window_phases(row: np.ndarray, window_start: int, cycle: Sequence[int], width: Width,
                  decision_seconds: int) -> np.ndarray:
    """Per-second phases (decision_seconds, nodes) of one window starting at absolute second `window_start`."""
    row = np.asarray(row, dtype=np.int8)
    out = np.repeat(fixed_phases(window_start, window_start + decision_seconds, cycle, width)[:, None],
                    row.shape[0], axis=1)
    held = row != FOLLOW_CYCLE
    out[:, held] = row[held][None, :]
    return out


def compile_plan(command: np.ndarray, root_step: int, total_steps: int, cycle: Sequence[int], width: Width,
                 decision_seconds: int = 30) -> np.ndarray:
    """Per-second plan (total_steps, nodes): fixed cycle everywhere except the command's windows from `root_step`."""
    command = validate_command(command)
    if root_step < 0 or root_step % decision_seconds:
        raise ValueError("root_step must be a non-negative multiple of the decision interval")
    if root_step + command.shape[0] * decision_seconds > total_steps:
        raise ValueError("the command extends past the replay horizon")
    plan = fixed_plan(total_steps, command.shape[1], cycle, width)
    for w in range(command.shape[0]):
        a = root_step + w * decision_seconds
        plan[a:a + decision_seconds] = window_phases(command[w], a, cycle, width, decision_seconds)
    return plan


def hamming_to_fixed(command: np.ndarray, root_step: int, cycle: Sequence[int], width: Width,
                     decision_seconds: int = 30) -> int:
    """Number of (window, node) entries whose held phase differs from the fixed cycle's phase in that window."""
    command = validate_command(command)
    if phase_schedule(cycle, width) is not None:
        # Per-entry widths (cycle not aligned with the windows): a held entry counts unless the fixed cycle shows the
        # held phase for the whole window. For aligned cycles this equals the expression below.
        held = command != FOLLOW_CYCLE
        count = 0
        for w in range(command.shape[0]):
            a = root_step + w * decision_seconds
            fixed = fixed_phases(a, a + decision_seconds, cycle, width)
            same = (fixed[:, None] == command[w][None, :]).all(axis=0)
            count += int(np.sum(held[w] & ~same))
        return count
    if width % decision_seconds or root_step % decision_seconds:
        raise ValueError("Hamming distance assumes cycle phases aligned with decision windows")
    fixed = np.asarray([fixed_phase_at(root_step + w * decision_seconds, cycle, width)
                        for w in range(command.shape[0])], dtype=np.int8)
    return int(np.sum((command != FOLLOW_CYCLE) & (command != fixed[:, None])))


def extent_and_duration(command: np.ndarray) -> tuple[int, int, int]:
    """(m changed nodes, d = longest per-node count of held windows, dose = held entries)."""
    held = validate_command(command) != FOLLOW_CYCLE
    return int(held.any(axis=0).sum()), int(held.sum(axis=0).max(initial=0)), int(held.sum())


def first_divergence(command: np.ndarray) -> int | None:
    """First window index with any held entry, or None for the pure fixed-time command."""
    held = validate_command(command) != FOLLOW_CYCLE
    rows = np.nonzero(held.any(axis=1))[0]
    return int(rows[0]) if rows.size else None
