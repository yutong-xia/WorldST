"""Helpers shared by the generators: configuration loading, atomic writes, a fork pool (serial where fork is missing),
run fingerprints and graph hop distances."""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
PINS = Path(__file__).resolve().parent / "pins.json"
_RUN: Any = None


def load_config(path: str | Path) -> dict[str, Any]:
    """A generation configuration; `locations.file` is resolved relative to the configuration's directory."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    cfg["_dir"] = str(path.resolve().parent)
    return cfg


def config_path(cfg: dict[str, Any], rel: str) -> Path:
    return (Path(cfg["_dir"]) / rel).resolve()


def pins() -> dict[str, Any]:
    return json.loads(PINS.read_text())


def to_json(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def atomic_write(path: Path, writer: Callable[[Path], Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    writer(tmp)
    os.replace(tmp, path)


def atomic_write_pair(items: list[tuple[Path, Callable[[Path], Any]]]) -> None:
    """Write several files so that either all of them or (after a crash) none is complete: every file is written to a
    temporary name first and renamed only when all writers succeeded; the last item is the completion marker."""
    tmps = []
    try:
        for path, writer in items:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".part")
            tmps.append((tmp, path))
            writer(tmp)
    except BaseException:
        for tmp, _ in tmps:
            tmp.unlink(missing_ok=True)
        raise
    for tmp, path in tmps:
        os.replace(tmp, path)


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    with open(path, "wb") as f:
        np.savez_compressed(f, **arrays)


def arrays_fingerprint(arrays: dict[str, np.ndarray]) -> str:
    """sha256 over the names, dtypes, shapes and bytes of the arrays (in name order)."""
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(arrays[k])
        h.update(f"{k}|{a.dtype.str}|{a.shape}\n".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def config_fingerprint(cfg: dict[str, Any], seed: int, *extra: bytes) -> str:
    """sha256 of the resolved configuration of one day: everything but the day list, plus the day's own row and any
    extra bytes (e.g. the location file)."""
    doc = {k: v for k, v in cfg.items() if k not in ("_dir", "days")}
    if isinstance(doc.get("generation"), dict):          # a stall timeout does not change any stored value
        doc["generation"] = {k: v for k, v in doc["generation"].items() if k != "pool_stall_seconds"}
    doc["day"] = next(r for r in cfg["days"] if int(r["seed"]) == int(seed))
    h = hashlib.sha256(json.dumps(doc, sort_keys=True, default=str).encode())
    for b in extra:
        h.update(hashlib.sha256(b).digest())
    return h.hexdigest()


RUN_FINGERPRINT = "run_fingerprint.json"


def check_run_fingerprint(ddir: Path, **current: str) -> None:
    """Record, or compare with, the fingerprints of a day's run (`config_sha256`, `baseline_sha256`) in
    `ddir/run_fingerprint.json`. A day directory started under another configuration or another baseline is refused,
    so `--resume` cannot mix replays of different runs. The file is run bookkeeping: it sits beside day.json, not in
    day.json or replays/, and is not part of the packed data."""
    path = Path(ddir) / RUN_FINGERPRINT
    stored = json.loads(path.read_text()) if path.is_file() else {}
    for k, v in current.items():
        if k in stored and stored[k] != v:
            raise SystemExit(f"{ddir}: {k} {v[:12]} differs from {stored[k][:12]} of the run that started this day; "
                             f"resume only with the same configuration and baseline (use a new --out, or remove "
                             f"{path.name} knowing that the stored replays belong to that run)")
    if any(stored.get(k) != v for k, v in current.items()):
        atomic_write(path, lambda p: Path(p).write_text(json.dumps({**stored, **current}, indent=1) + "\n"))


def write_json(path: Path, doc: dict[str, Any], overwrite: bool = False) -> None:
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; a run is never overwritten")
    atomic_write(path, lambda p: Path(p).write_text(json.dumps(doc, indent=1, default=to_json, allow_nan=False) + "\n"))


def _call(item: tuple[int, Any]) -> tuple[int, Any]:
    i, task = item
    return i, _RUN(task)


def run_pool(fn: Callable[[Any], Any], tasks: list[Any], workers: int, on_done: Callable[[Any], None],
             stall_seconds: int, max_attempts: int = 6) -> None:
    """Run `fn` over `tasks` in a fork pool. If no task finishes for `stall_seconds`, the pool is terminated and the
    unfinished tasks run again in a fresh pool; replays are deterministic, so a rerun stores the same result."""
    global _RUN
    _RUN = fn
    if "fork" not in multiprocessing.get_all_start_methods():
        # The workers are closures over the loaded simulator context, which a spawned process cannot receive: where
        # fork is missing (Windows), the tasks run one after the other in this process.
        print("no fork start method on this platform: running the tasks serially", flush=True)
        for task in tasks:
            on_done(fn(task))
        return
    pending = dict(enumerate(tasks))
    for attempt in range(1, max_attempts + 1):
        if not pending:
            return
        pool = multiprocessing.get_context("fork").Pool(max(1, min(workers, len(pending))))
        try:
            results = pool.imap_unordered(_call, list(pending.items()), chunksize=1)
            while pending:
                try:
                    i, result = results.next(timeout=stall_seconds)
                except multiprocessing.TimeoutError:
                    print(f"{time.strftime('%H:%M:%S')} no task finished for {stall_seconds}s; rerunning "
                          f"{len(pending)} task(s) (attempt {attempt + 1})", flush=True)
                    break
                except StopIteration:
                    break
                del pending[i]
                on_done(result)
        finally:
            pool.terminate()
            pool.join()
    if pending:
        raise RuntimeError(f"{len(pending)} task(s) unfinished after {max_attempts} pool attempts")


def worker_count(requested: int | None, n_tasks: int) -> int:
    return max(1, min(requested or (os.cpu_count() or 1), os.cpu_count() or 1, max(1, n_tasks)))


def hop_distances(adjacency: np.ndarray) -> np.ndarray:
    """(n, n) graph hop distance (breadth-first; self loops ignored; -1 if unreachable)."""
    a = np.asarray(adjacency) > 0
    n = a.shape[0]
    dist = np.full((n, n), -1, dtype=np.int64)
    for s in range(n):
        dist[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for i in frontier:
                for j in np.nonzero(a[i])[0]:
                    if dist[s, j] < 0:
                        dist[s, j] = dist[s, i] + 1
                        nxt.append(int(j))
            frontier = nxt
    return dist


def matches(replay_id: str, patterns: list[str] | None) -> bool:
    """True when no filter is given or `replay_id` matches one of the shell-style patterns."""
    if not patterns:
        return True
    from fnmatch import fnmatchcase
    return any(fnmatchcase(replay_id, p) for p in patterns)
