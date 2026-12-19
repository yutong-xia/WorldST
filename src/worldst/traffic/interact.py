"""Interact of the traffic subsets: closed-loop control of one CityFlow day from a branch point.

An episode replays the day from t=0 under the fixed-time plan A0 up to the branch point, so every controller takes over
from the same state, then advances one 30 s decision at a time with the row its controller chooses. The loop follows
`sim.run_replay` (every intersection's phase is written every second, then `next_step`; lane states are read every
10 s), so an episode that executes a stored command reproduces that stored replay.

Candidates are scored in the simulator by `Episode.snapshot_costs`, which takes a CityFlow snapshot of the episode, loads
it for each candidate and restores the state afterwards (checked by a fingerprint).

On WorldST-T196 (per-entry cycle widths, a 10 s frame can span two phases) the episode also records each frame's phase
occupancy from the phases it writes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .network import Network
from .plan import fixed_phase_at, window_phases
from .sim import Clock

HIST_FRAMES = 90
N_PHASE_INDEX = 9                       # phases 0..8


def frames_span_phases(clock: Clock) -> bool:
    """True when a 10 s frame can span two phases (WorldST-T196: per-entry cycle widths); the episode then records
    each frame's phase occupancy."""
    w, dec, obs = clock.width, int(clock.decision_seconds), int(clock.observe_seconds)
    return not (isinstance(w, (int, np.integer)) and w % obs == 0 and dec % obs == 0)


@dataclass
class Episode:
    """Live state of one closed-loop episode. Frames are recorded from `root - 900 s` (the model history) on."""
    engine_config: str
    net: Network
    clock: Clock
    root_step: int
    engine: Any = None
    step: int = 0
    frame_t: list[int] = field(default_factory=list)
    lanes: list[np.ndarray] = field(default_factory=list)        # (N, 24) int16 per frame: [vehicles, waiting]
    phase: list[np.ndarray] = field(default_factory=list)        # (N,) int8 phase in force at the frame's last second
    rows: list[np.ndarray] = field(default_factory=list)         # executed command rows from the root
    cost_frames: list[float] = field(default_factory=list)       # waiting vehicles x 10 s on incoming lanes, after root
    occ: list[np.ndarray] = field(default_factory=list)          # (N, 9) uint8 seconds per phase 0..8 per frame (T196)
    vehicles_end: int = 0
    finished_after_root: int = 0
    _entered: int = 0
    _seen: set = field(default_factory=set)
    _track_occ: bool = False
    _secs: list = field(default_factory=list)                    # phases written in the last `observe_seconds` seconds

    def reset(self) -> "Episode":
        import cityflow  # type: ignore[import-not-found]
        self.engine = cityflow.Engine(self.engine_config, thread_num=1)
        self.step, self.vehicles_end, self.finished_after_root, self._entered = 0, 0, 0, 0
        self.frame_t, self.lanes, self.phase, self.rows = [], [], [], []
        self.cost_frames, self.occ, self._secs = [], [], []
        self._seen = set()
        self._track_occ = frames_span_phases(self.clock)
        start = self.root_step - HIST_FRAMES * self.clock.observe_seconds
        n = self.net.n
        while self.step < self.root_step:
            ph = np.full(n, fixed_phase_at(self.step, self.clock.cycle, self.clock.width), dtype=np.int8)
            self._advance(ph, start)
        if len(self.frame_t) != HIST_FRAMES:
            raise RuntimeError(f"history has {len(self.frame_t)} frames, not {HIST_FRAMES}")
        self._seen = set(self.engine.get_vehicles())
        self._initial = len(self._seen)
        return self

    def _advance(self, phases: np.ndarray, record_from: int) -> None:
        for i, node in enumerate(self.net.nodes):
            self.engine.set_tl_phase(node, int(phases[i]))
        self.engine.next_step()
        self.step += 1
        t, obs = self.step, self.clock.observe_seconds
        if self._track_occ:                     # the written phase of second t-1, as the stored 1 s phase record
            self._secs.append(np.asarray(phases, dtype=np.int8).copy())
            if len(self._secs) > obs:
                del self._secs[0]
        if self.step > self.root_step:
            for vid in self.engine.get_vehicles():
                if vid not in self._seen:
                    self._seen.add(vid)
                    self._entered += 1
        if t % obs == 0 and t > record_from:
            lc, lw = self.engine.get_lane_vehicle_count(), self.engine.get_lane_waiting_vehicle_count()
            c = np.asarray([[lc.get(l, 0) for l in ls] for ls in self.net.incoming], dtype=np.int16)
            w = np.asarray([[lw.get(l, 0) for l in ls] for ls in self.net.incoming], dtype=np.int16)
            self.frame_t.append(t)
            self.lanes.append(np.concatenate([c, w], axis=-1))
            self.phase.append(np.asarray(phases, dtype=np.int8).copy())
            if self._track_occ:                 # seconds t-obs .. t-1
                sec = np.stack(self._secs)
                self.occ.append((sec[..., None] == np.arange(N_PHASE_INDEX)).sum(axis=0).astype(np.uint8))
            if t > self.root_step:
                self.cost_frames.append(float(w.sum()) * obs)

    def act(self, row: np.ndarray) -> None:
        """Execute one decision window (30 s) with `row` (N,), FOLLOW_CYCLE entries following the fixed cycle."""
        row = np.asarray(row, dtype=np.int8)
        dec = self.clock.decision_seconds
        if (self.step - self.root_step) % dec:
            raise RuntimeError("act() called off the decision grid")
        win = window_phases(row, self.step, self.clock.cycle, self.clock.width, dec)
        start = self.root_step - HIST_FRAMES * self.clock.observe_seconds
        for s in range(dec):
            self._advance(win[s], start)
        self.rows.append(row.copy())
        vin = self.engine.get_vehicle_count()
        self.vehicles_end = int(vin)
        self.finished_after_root = int(self._initial + self._entered - vin)

    @property
    def decision(self) -> int:
        return len(self.rows)

    def fingerprint(self) -> str:
        """sha256 of every vehicle's reported state except `route`, and the engine time. CityFlow reports the remaining
        route before a snapshot and the full route after `load` (every other field is equal), so the route string is
        left out."""
        import hashlib
        h = hashlib.sha256(f"t={self.engine.get_current_time()}".encode())
        for vid in sorted(self.engine.get_vehicles()):
            info = {k: v for k, v in self.engine.get_vehicle_info(vid).items() if k != "route"}
            h.update((vid + "|" + repr(sorted(info.items()))).encode())
        return h.hexdigest()

    def snapshot_costs(self, cands: np.ndarray, windows: int) -> np.ndarray:
        """True waiting vehicle-seconds of each candidate's first `windows` decisions from the current state, by CityFlow
        snapshot and load in this engine; the state is restored afterwards and checked by fingerprint."""
        dec, obs = self.clock.decision_seconds, self.clock.observe_seconds
        snap, fp = self.engine.snapshot(), self.fingerprint()
        out = np.zeros(len(cands))
        try:
            for k, cmd in enumerate(cands):
                self.engine.load(snap)
                total, t = 0.0, self.step
                for w in range(windows):
                    win = window_phases(np.asarray(cmd[w], dtype=np.int8), t, self.clock.cycle, self.clock.width, dec)
                    for sec in range(dec):
                        for i, node in enumerate(self.net.nodes):
                            self.engine.set_tl_phase(node, int(win[sec][i]))
                        self.engine.next_step()
                        t += 1
                        if t % obs == 0:
                            lw = self.engine.get_lane_waiting_vehicle_count()
                            total += float(sum(lw.get(l, 0) for ls in self.net.incoming for l in ls)) * obs
                out[k] = total
        finally:                    # the episode's own state and clock come back even when a candidate fails
            self.engine.load(snap)
        if self.fingerprint() != fp:
            raise RuntimeError("snapshot load did not restore the episode state")
        return out

    def history(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(hist_lanes (90, N, 24) int16, hist_phase (90, N) int8, hist_t (90,)) ending now."""
        return (np.stack(self.lanes[-HIST_FRAMES:]), np.stack(self.phase[-HIST_FRAMES:]),
                np.asarray(self.frame_t[-HIST_FRAMES:], dtype=np.int64))

    def history_occ(self) -> np.ndarray:
        """(90, N, 9) uint8 seconds per phase 0..8 of the history frames (WorldST-T196)."""
        if not self._track_occ:
            raise RuntimeError("frames show one phase on this network: no occupancy is recorded")
        return np.stack(self.occ[-HIST_FRAMES:])

    def lane_count(self) -> dict[str, int]:
        return self.engine.get_lane_vehicle_count()

    def close(self) -> None:
        self.engine = None
