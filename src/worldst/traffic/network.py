"""Static facts of a road layout read from the CoLight roadnet JSON: phase-to-lane release masks and movements.

Pure json/numpy. Incoming lane order per intersection is the order of `incoming` (`assets.graph_of`)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_LANES = 12
N_PHASES = 8


@dataclass(frozen=True)
class Network:
    nodes: list[str]
    adjacency: np.ndarray                      # (n, n) binary with self loops
    incoming: list[list[str]]                  # n lists of 12 lane ids
    phase_to_lane: np.ndarray                  # (8, n, 12) bool: lane released by phase p+1
    movements: list[list[list[tuple[str, str]]]]   # [node][phase 0..8] -> (incoming lane, outgoing lane)
    phase0_in_cycle: bool = False              # the fixed cycle shows phase 0 (WorldST-T196)

    @property
    def n(self) -> int:
        return len(self.nodes)


def build_network(roadnet: Path, nodes: list[str], adjacency: np.ndarray,
                  incoming: dict[str, list[str]]) -> Network:
    spec = {row["id"]: row for row in json.loads(Path(roadnet).read_text())["intersections"]}
    inc = [list(incoming[node]) for node in nodes]
    if any(len(lanes) != N_LANES for lanes in inc):
        raise ValueError(f"every node must have {N_LANES} incoming lanes")
    mask = np.zeros((N_PHASES, len(nodes), N_LANES), dtype=bool)
    movements: list[list[list[tuple[str, str]]]] = []
    for i, node in enumerate(nodes):
        row = spec[node]
        phases = row["trafficLight"]["lightphases"]
        if len(phases) != N_PHASES + 1:
            raise ValueError(f"{node}: expected 9 light phases (0 plus 1..8), found {len(phases)}")
        per_phase = []
        for p, phase in enumerate(phases):
            moves = []
            for link_index in phase["availableRoadLinks"]:
                link = row["roadLinks"][link_index]
                for ll in link["laneLinks"]:
                    moves.append((f"{link['startRoad']}_{ll['startLaneIndex']}",
                                  f"{link['endRoad']}_{ll['endLaneIndex']}"))
            per_phase.append(moves)
            if p >= 1:
                lanes = {m[0] for m in moves}
                mask[p - 1, i] = [lane in lanes for lane in inc[i]]
        movements.append(per_phase)
    return Network(list(nodes), np.asarray(adjacency), inc, mask, movements)
