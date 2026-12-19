"""CoLight scenario files: download at the pinned revision, file checks, the road-layout graph and the CityFlow engine
configuration. Pure json/numpy (no simulator import)."""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from ..common import pins

RAW_URL = "https://raw.githubusercontent.com/{owner_repo}/{revision}/{path}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def colight_files(scenario: str | None = None) -> dict[str, str]:
    """Repository path -> expected digest of the pinned CoLight files (all, or one scenario such as Hangzhou_4_4)."""
    files = pins()["colight"]["files"]
    if scenario is None:
        return dict(files)
    prefix = scenario.replace("_", "/", 1) + "/"
    return {p: d for p, d in files.items() if p.startswith("data/" + prefix)}


def fetch(dest: Path, scenario: str | None = None) -> list[Path]:
    """Download the pinned CoLight files into `dest` (keeping the repository layout) and check every file; a file
    already present and passing the check is kept."""
    pin = pins()["colight"]
    owner_repo = pin["repository"].split("github.com/", 1)[1]
    out = []
    for rel, digest in colight_files(scenario).items():
        path = Path(dest) / rel
        if not (path.is_file() and sha256_file(path) == digest):
            path.parent.mkdir(parents=True, exist_ok=True)
            url = RAW_URL.format(owner_repo=owner_repo, revision=pin["revision"], path=rel)
            tmp = path.with_name(path.name + ".part")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            if sha256_file(tmp) != digest:
                tmp.unlink()
                raise SystemExit(f"{url}: downloaded file does not match the pinned CoLight file")
            tmp.replace(path)
        out.append(path)
    return out


def scenario_paths(scn: dict[str, Any], assets: Path) -> tuple[Path, Path]:
    """The roadnet and flow files of a configuration's `scenario` block under the assets directory, both checked."""
    base = Path(assets) / "data" / scn["colight_dir"]
    want = colight_files()
    paths = []
    for name in (scn["roadnet_file"], scn["flow_file"]):
        path = base / name
        rel = f"data/{scn['colight_dir']}/{name}"
        if not path.is_file():
            raise SystemExit(f"{path} is missing; run `PYTHONPATH=src python -m worldst.fetch_assets --out {assets}`")
        if sha256_file(path) != want[rel]:
            raise SystemExit(f"{path} differs from the pinned CoLight file")
        paths.append(path)
    return paths[0], paths[1]


def flow_entries(real_flow: Path, demand: dict[str, Any]) -> list[dict[str, Any]]:
    """The entries of the CoLight flow file (the route pool), checked against the configured count, span and rate."""
    entries = json.loads(Path(real_flow).read_text())
    if len(entries) != int(demand["real_flow_entries"]):
        raise SystemExit(f"the real flow file has {len(entries)} entries, not {demand['real_flow_entries']}")
    span = max(int(e["startTime"]) for e in entries) + 1
    expected = len(entries) / float(demand["real_flow_span_seconds"])
    if abs(expected - float(demand["mean_rate_veh_per_second"])) > 1e-9:
        raise SystemExit(f"R = {expected} from the flow file differs from the configured mean rate")
    if not (0.9 * float(demand["real_flow_span_seconds"]) <= span <= float(demand["real_flow_span_seconds"])):
        raise SystemExit(f"the real flow file spans {span} s, not the configured {demand['real_flow_span_seconds']} s")
    return entries


def load_graph(roadnet_path: Path) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """Intersection order (non-virtual, roadnet order), row-normalised adjacency with self loops, incoming lanes."""
    roadnet = json.loads(Path(roadnet_path).read_text())
    nodes = [row["id"] for row in roadnet["intersections"] if not row.get("virtual", False)]
    node_index = {node: i for i, node in enumerate(nodes)}
    adjacency = np.eye(len(nodes), dtype=np.float32)
    incoming: dict[str, list[str]] = {node: [] for node in nodes}
    for road in roadnet["roads"]:
        start, end = road["startIntersection"], road["endIntersection"]
        if end in incoming:
            incoming[end].extend(f"{road['id']}_{lane}" for lane in range(len(road["lanes"])))
        if start in node_index and end in node_index:
            adjacency[node_index[start], node_index[end]] = 1.0
            adjacency[node_index[end], node_index[start]] = 1.0
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    return nodes, adjacency, incoming


def graph_of(roadnet: Path, node_count: int) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """Intersection order, symmetric binary adjacency with self loops, incoming lanes per intersection."""
    nodes, normalized, incoming = load_graph(roadnet)
    adjacency = (normalized > 0).astype(np.float32)
    if not np.array_equal(adjacency, adjacency.T):
        raise SystemExit("the adjacency among the intersections is not symmetric")
    if not np.all(np.diag(adjacency) == 1.0):
        raise SystemExit("the adjacency has no self-loops")
    if adjacency.sum(axis=1).min() <= 1.0:
        raise SystemExit("an intersection has no neighbour")
    reach, frontier = {0}, [0]
    while frontier:
        i = frontier.pop()
        for j in np.nonzero(adjacency[i])[0]:
            if int(j) not in reach:
                reach.add(int(j)); frontier.append(int(j))
    if len(reach) != len(nodes):
        raise SystemExit("the graph among the intersections is not connected")
    if len(nodes) != int(node_count):
        raise SystemExit(f"the roadnet has {len(nodes)} intersections, not the configured {node_count}")
    return nodes, adjacency, incoming


def write_engine_config(scn: dict[str, Any], scenario_dir: Path, flow_file: str, out_dir: Path) -> Path:
    """CityFlow engine configuration reading `roadnet_file` and `flow_file` from `scenario_dir`."""
    payload = {
        "interval": float(scn["interval_seconds"]),
        "seed": int(scn["cityflow_seed"]),
        "dir": str(Path(scenario_dir).resolve()) + "/",
        "roadnetFile": scn["roadnet_file"],
        "flowFile": flow_file,
        "rlTrafficLight": bool(scn["rl_traffic_light"]),
        "laneChange": False,
        "saveReplay": False,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "cityflow_config.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
