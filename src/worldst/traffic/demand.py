"""Synthetic demand of a traffic day: the vehicle flow file CityFlow replays.

Departures are Poisson with rate s R m(h) f_day per second (s the demand scale, R the mean rate of the CoLight flow
file, m a fixed 24-hour profile, f_day a log-normal factor per simulated day), and every departing vehicle copies the
route and attributes of an entry of the CoLight flow file, drawn with probability proportional to a log-normal weight of
the entry's origin road. Every draw comes from numpy.random.default_rng([day_seed, purpose]) with the purposes below,
so the flow file is a function of the day seed and the scale.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .assets import write_engine_config

PURPOSE = {"day_factor": 11, "departures": 12, "routes": 13, "design": 21, "spatial": 31}


def settings_of(demand: dict[str, Any]) -> dict[str, Any]:
    """The demand settings the generator reads, from a configuration's `demand` block."""
    return {"total_seconds": int(demand["total_seconds"]), "day_seconds": int(demand["day_seconds"]),
            "profile": [float(v) for v in demand["profile"]], "mean_rate": float(demand["mean_rate_veh_per_second"]),
            "day_factor_sigma": float(demand["day_factor_sigma"]),
            "spatial": {"enabled": True, "sigma_s": float(demand["origin_weight_sigma"])}}


def profile_at(profile: list[float], hour: np.ndarray | float) -> np.ndarray:
    """m(h), linearly interpolated between the 24 hour marks and cyclic between hour 23 and hour 0."""
    table = np.asarray(profile, dtype=np.float64)
    h = np.asarray(hour, dtype=np.float64) % 24.0
    lo = np.floor(h).astype(np.int64) % 24
    frac = h - np.floor(h)
    return table[lo] * (1.0 - frac) + table[(lo + 1) % 24] * frac


def departure_counts(settings: dict[str, Any], scale: float, day_factors: np.ndarray, seed: int) -> np.ndarray:
    """Vehicles departing in each whole second of the run. m is piecewise linear between whole-second hour marks, so
    the integral of the rate over one second is its value at the midpoint of that second."""
    total, day_seconds = settings["total_seconds"], settings["day_seconds"]
    t = np.arange(total, dtype=np.float64)
    hour = 24.0 * ((t % day_seconds) + 0.5) / day_seconds
    factor = np.asarray(day_factors, dtype=np.float64)[(t // day_seconds).astype(np.int64)]
    rate = scale * settings["mean_rate"] * profile_at(settings["profile"], hour) * factor
    return np.random.default_rng([seed, PURPOSE["departures"]]).poisson(rate)


def draw_day_factors(settings: dict[str, Any], seed: int) -> np.ndarray:
    """One log-normal(0, sigma) factor per simulated day."""
    rng = np.random.default_rng([seed, PURPOSE["day_factor"]])
    return np.exp(rng.normal(0.0, settings["day_factor_sigma"], size=2))


def origin_of(entry: dict[str, Any]) -> str:
    """An entry's origin road: the first road of its route."""
    return str(entry["route"][0])


def draw_origin_weights(entries: list[dict[str, Any]], seed: int, sigma_s: float) -> dict[str, Any]:
    """One log-normal(0, sigma_s^2) weight per origin road of the flow file (origins in `numpy.unique` order),
    renormalised so the share-weighted mean weight is 1."""
    origins = np.asarray([origin_of(e) for e in entries])
    unique, counts = np.unique(origins, return_counts=True)
    shares = counts.astype(np.float64) / counts.sum()
    rng = np.random.default_rng([seed, PURPOSE["spatial"]])
    raw = np.exp(rng.normal(0.0, float(sigma_s), size=len(unique)))
    denom = float(np.sum(shares * raw))
    weights = raw / denom
    return {"origins": [str(o) for o in unique], "weights": [float(w) for w in weights],
            "shares": [float(p) for p in shares], "sigma_s": float(sigma_s),
            "map": {str(o): float(w) for o, w in zip(unique, weights)}}


def flow_records(entries: list[dict[str, Any]], counts: np.ndarray, seed: int,
                 origin_weight_map: dict[str, float]) -> list[dict[str, Any]]:
    """One flow entry per departing vehicle, sorted by departure second, each a copy of an entry of the flow file."""
    total = int(counts.sum())
    rng = np.random.default_rng([seed, PURPOSE["routes"]])
    weights = np.asarray([origin_weight_map[origin_of(e)] for e in entries], dtype=np.float64)
    picks = rng.choice(len(entries), size=total, p=weights / weights.sum())
    records, cursor = [], 0
    for second in np.nonzero(counts)[0]:
        for _ in range(int(counts[second])):
            record = copy.deepcopy(entries[int(picks[cursor])])
            record["startTime"] = int(second)
            record["endTime"] = int(second)
            records.append(record)
            cursor += 1
    return records


def flow_bytes(records: list[dict[str, Any]]) -> bytes:
    return (json.dumps(records, separators=(",", ":")) + "\n").encode()


def generate_flow(entries: list[dict[str, Any]], settings: dict[str, Any], seed: int,
                  scale: float) -> tuple[bytes, dict[str, Any]]:
    """The day's flow file and its record (seed, scale, day factors, vehicles, digest, streams, origin weights)."""
    factors = draw_day_factors(settings, seed)
    counts = departure_counts(settings, scale, factors, seed)
    spatial = draw_origin_weights(entries, seed, settings["spatial"]["sigma_s"])
    records = flow_records(entries, counts, seed, spatial["map"])
    payload = flow_bytes(records)
    meta = {"seed": seed, "scale": scale, "day_factors": [float(v) for v in factors],
            "n_vehicles": len(records), "total_seconds": settings["total_seconds"],
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rng": {purpose: [seed, code] for purpose, code in PURPOSE.items() if purpose != "design"},
            "spatial": {"sigma_s": spatial["sigma_s"], "origins": spatial["origins"],
                        "weights": spatial["weights"], "shares": spatial["shares"]}}
    return payload, meta


def prepare_day(cfg: dict[str, Any], roadnet: Path, entries: list[dict[str, Any]], work: Path,
                seed: int) -> tuple[Path, dict[str, Any]]:
    """Write the day's flow file and its CityFlow engine configuration under `work`; returns the engine configuration
    path and the flow record. The roadnet is copied next to the flow file, where CityFlow reads both."""
    scn, scale = cfg["scenario"], float(cfg["demand"]["scale"])
    flows = Path(work) / "flows"
    flows.mkdir(parents=True, exist_ok=True)
    local_roadnet = flows / scn["roadnet_file"]
    if not local_roadnet.is_file() or local_roadnet.read_bytes() != Path(roadnet).read_bytes():
        local_roadnet.write_bytes(Path(roadnet).read_bytes())
    payload, meta = generate_flow(entries, settings_of(cfg["demand"]), seed, scale)
    name = f"{cfg['subset']}_day{seed}_s{scale:g}.json"
    path = flows / name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        path.write_bytes(payload)
    meta["file"] = str(path)
    engine = write_engine_config(scn, flows, name, Path(work) / "engine" / f"day{seed}_s{scale:g}")
    return engine, meta
