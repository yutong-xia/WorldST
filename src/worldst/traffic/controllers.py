"""Record behaviour policies, called once per 30 s decision with the engine's lane counts.

Each returns an int8 row (nodes,) of held phases 1..8 for the coming window. Fixed-time is the day baseline and
needs no controller. The version string is recorded with every behaviour trajectory."""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .network import Network
from .plan import LEGAL_PHASES

CONTROLLER_VERSION = "worldst-controllers-v1"


def pressure(net: Network, node: int, phase: int, lane_count: Mapping[str, int]) -> int:
    """Max-pressure of `phase`: sum over released movements of (incoming count - outgoing count)."""
    return sum(lane_count.get(a, 0) - lane_count.get(b, 0) for a, b in net.movements[node][phase])


def max_pressure_row(net: Network, lane_count: Mapping[str, int]) -> np.ndarray:
    row = np.empty(net.n, dtype=np.int8)
    for i in range(net.n):
        scores = [pressure(net, i, p, lane_count) for p in LEGAL_PHASES]
        row[i] = LEGAL_PHASES[int(np.argmax(scores))]     # ties: lowest phase
    return row


class MaxPressure:
    def __init__(self, net: Network, **_: Any):
        self.net = net

    def decide(self, k: int, step: int, lane_count: Mapping[str, int]) -> np.ndarray:
        return max_pressure_row(self.net, lane_count)


class PerturbedMaxPressure:
    """Max-pressure, each node-window replaced by a uniform random legal phase with probability `epsilon`."""

    def __init__(self, net: Network, seed: int, epsilon: float, **_: Any):
        self.net, self.epsilon = net, float(epsilon)
        self.rng = np.random.default_rng(seed)

    def decide(self, k: int, step: int, lane_count: Mapping[str, int]) -> np.ndarray:
        row = max_pressure_row(self.net, lane_count)
        flip = self.rng.random(self.net.n) < self.epsilon
        row[flip] = self.rng.choice(LEGAL_PHASES, size=int(flip.sum()))
        return row


class ConstrainedRandom:
    """Uniform random legal phase per node-window; with probability `p_stay` a node repeats its previous phase."""

    def __init__(self, net: Network, seed: int, p_stay: float, **_: Any):
        self.net, self.p_stay = net, float(p_stay)
        self.rng = np.random.default_rng(seed)
        self.prev: np.ndarray | None = None

    def decide(self, k: int, step: int, lane_count: Mapping[str, int]) -> np.ndarray:
        row = self.rng.choice(LEGAL_PHASES, size=self.net.n).astype(np.int8)
        if self.prev is not None:
            stay = self.rng.random(self.net.n) < self.p_stay
            row[stay] = self.prev[stay]
        self.prev = row
        return row


KINDS = {"max_pressure": MaxPressure, "perturbed_max_pressure": PerturbedMaxPressure,
         "constrained_random": ConstrainedRandom}


def build_controller(spec: Mapping[str, Any], net: Network):
    """`spec` = {"kind", "seed", **params}; built inside the worker so no live object crosses processes."""
    return KINDS[spec["kind"]](net, **{k: v for k, v in spec.items() if k != "kind"})


def behaviour_summary(command: np.ndarray) -> dict[str, float]:
    """Action entropy (nats) and phase coverage of a realised command (windows, nodes)."""
    counts = np.bincount(command[command > 0].ravel(), minlength=len(LEGAL_PHASES) + 1)[1:].astype(float)
    p = counts / max(counts.sum(), 1.0)
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return {"action_entropy_nats": entropy, "phase_coverage": float((counts > 0).mean())}
