"""Unit graph of a power or water subset and the static connectivity checks of the legal mask. Pure numpy.

A unit is a power line or a water link. Each has two endpoint nodes (power: substations; water: hydraulic nodes). Units
are adjacent when they share a node; hop distances are on that line graph.

Connectivity (applied to the joint set a candidate ever takes out, together with units already out in the baseline):
* power: every substation stays in one connected component (Grid2Op ends the episode with `BackendError ... Isolated
  bus` when a substation is cut off);
* water: every demand node keeps a path to a source node (tank, reservoir or a negative-demand supply junction).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..common import hop_distances


@dataclass(frozen=True)
class UnitGraph:
    domain: str                          # power | water
    unit_names: list[str]
    node_names: list[str]
    endpoints: np.ndarray                # (units, 2) int: from / to node index (Grid2Op origin/extremity; WNTR start/end)
    adjacency: np.ndarray                # (units, units) bool, no self loops
    source_nodes: tuple[int, ...] = ()   # water: tanks, reservoirs, negative-demand junctions
    demand_nodes: tuple[int, ...] = ()   # water: positive-demand junctions
    static: dict = field(default_factory=dict)   # per-unit static features (thermal limit, V_nom, length, ...)

    @property
    def n(self) -> int:
        return len(self.unit_names)

    @property
    def hops(self) -> np.ndarray:
        return hop_distances(self.adjacency)


def build_unit_graph(domain: str, unit_names: list[str], node_names: list[str], endpoints: np.ndarray,
                     source_nodes: tuple[int, ...] = (), demand_nodes: tuple[int, ...] = (),
                     static: dict | None = None) -> UnitGraph:
    ends = np.asarray(endpoints, dtype=np.int64)
    if ends.shape != (len(unit_names), 2):
        raise ValueError(f"endpoints shape {ends.shape} for {len(unit_names)} units")
    a = np.zeros((len(unit_names), len(unit_names)), dtype=bool)
    for i, (u, v) in enumerate(ends):
        a[i] = (ends[:, 0] == u) | (ends[:, 1] == u) | (ends[:, 0] == v) | (ends[:, 1] == v)
    np.fill_diagonal(a, False)
    return UnitGraph(domain, list(unit_names), list(node_names), ends, a, tuple(int(x) for x in source_nodes),
                     tuple(int(x) for x in demand_nodes), dict(static or {}))


def incidence(g: UnitGraph) -> np.ndarray:
    """Signed node-link incidence (nodes, units): +1 where the unit ends at the node, -1 where it starts there."""
    b = np.zeros((len(g.node_names), g.n), dtype=np.float64)
    for j, (u, v) in enumerate(g.endpoints):
        b[v, j] += 1.0
        b[u, j] -= 1.0
    return b


def _components(n_nodes: int, edges: np.ndarray) -> np.ndarray:
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for u, v in edges:
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv
    return np.asarray([find(i) for i in range(n_nodes)])


def components_without(g: UnitGraph, out_units) -> np.ndarray:
    """Component label per node after removing `out_units`."""
    keep = np.ones(g.n, dtype=bool)
    keep[list(out_units)] = False
    return _components(len(g.node_names), g.endpoints[keep])


def keeps_connected(g: UnitGraph, out_units) -> bool:
    """The static islanding check of the legal mask (module docstring)."""
    comp = components_without(g, out_units)
    if g.domain == "power":
        return len(set(comp.tolist())) == 1
    if g.domain == "water":
        src = {int(comp[s]) for s in g.source_nodes}
        return all(int(comp[d]) in src for d in g.demand_nodes)
    raise ValueError(g.domain)


def islanded_nodes(g: UnitGraph, out_units) -> list[int]:
    """Power: nodes outside the largest component; water: demand nodes cut off from every source."""
    comp = components_without(g, out_units)
    if g.domain == "power":
        labels, counts = np.unique(comp, return_counts=True)
        main = labels[int(np.argmax(counts))]
        return [i for i in range(len(comp)) if comp[i] != main]
    src = {int(comp[s]) for s in g.source_nodes}
    return [d for d in g.demand_nodes if int(comp[d]) not in src]
