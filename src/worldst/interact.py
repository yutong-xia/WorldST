"""Run one Interact episode from a branch point of a generated day.

    PYTHONPATH=src python -m worldst.interact --config configs/generation/worldst_w40.yaml --day-dir out/WorldST-W40/day_20001

Traffic: the planner replans at every 30 s decision among K = 8 candidate plans scored by the controller (`persistence`:
the reference predictor; `simulator`: true lookahead by CityFlow snapshot), or a rule controller (`fixed_time`,
`max_pressure`); the episode runs `--decisions` decisions. When every executed decision follows the fixed cycle, the
episode's trajectory is compared with the stored day baseline at the same frames, as far as the baseline covers them
(`compared_frames` of `episode_frames`; an evening branch point is covered only in part). Power and water: the two units of
the branch point's scheduling set are scheduled by `persistence` (the predictor planner) or `first_legal`. The episode
record is printed as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .common import load_config
from .predictors import Persistence


CONTROLLERS = {"traffic": ("persistence", "simulator", "fixed_time", "max_pressure"),
               "power": ("persistence", "first_legal"), "water": ("persistence", "first_legal")}


def compare_to_reference(base: dict, rec: dict) -> dict:
    """Episode frames against the stored baseline, only on the frames the baseline covers (an evening branch point runs
    past its end): whether they match, and how many frames were compared of how many the episode has."""
    n = int(np.searchsorted(rec["frame_t"], base["frame_t"][-1], side="right"))
    frame_t = rec["frame_t"][:n]
    pos = np.searchsorted(base["frame_t"], frame_t)
    stored = np.concatenate([base["lane_count"][pos], base["lane_wait"][pos]], axis=-1)
    return {"matches_stored_reference": bool(np.array_equal(base["frame_t"][pos], frame_t)
                                             and np.array_equal(stored, rec["lanes"][:n])),
            "compared_frames": n, "episode_frames": int(len(rec["frame_t"]))}


def traffic_episode(cfg: dict, a: argparse.Namespace) -> dict:
    from .traffic import planner as PL
    from .traffic.demand import prepare_day
    from .traffic.design import pool_nodes
    from .traffic.generate import day_role, read_locations, road_layout
    doc = json.loads((Path(a.day_dir) / "day.json").read_text())
    root = doc["roots"][a.branch_point]
    seed = int(doc["day_seed"])
    role, _ = day_role(cfg, seed)
    lay = road_layout(cfg, Path(a.assets))
    engine_config, _ = prepare_day(cfg, lay["roadnet"], lay["entries"], Path(a.work), seed)
    pool = pool_nodes(role, cfg["locations"]["pools"], read_locations(cfg)[0], lay["net"].nodes,
                      cfg["locations"].get("unlabeled_split"))
    ctl = {"persistence": lambda: PL.Planner("persistence", PL.predictor_scorer(Persistence())),
           "simulator": lambda: PL.Planner("simulator", PL.simulator_scorer()),
           "fixed_time": PL.FixedTime, "max_pressure": PL.MaxPressureRule}[a.controller]()
    rec = PL.run_episode(ctl, str(engine_config), lay["net"], lay["clock"], int(root["step"]), pool, seed, a.decisions)
    if all(all(v == -1 for v in row) for row in rec["rows"]):
        base = np.load(Path(a.day_dir) / "replays" / "baseline.npz")
        rec.update(compare_to_reference(base, rec))
    rec["root_id"] = root["root_id"]
    del rec["lanes"], rec["frame_t"]
    return rec


def switching_episode(cfg: dict, a: argparse.Namespace) -> dict:
    from .switching import interact as E
    world = E.World(cfg, E.metric_config_for(cfg), a.grid2op_data)
    day, base, root, pair = E.episode_inputs(world, a.day_dir, a.branch_point)
    ctl = E.PredictorPlanner(Persistence(), "persistence") if a.controller == "persistence" else E.FirstLegal()
    return {"controller": ctl.name, **E.Episode(world, day, base, root, pair).run(ctl)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/generation/worldst_<subset>.yaml")
    ap.add_argument("--day-dir", required=True, help="a generated day (OUT/day_<seed>) holding its branch points")
    ap.add_argument("--branch-point", type=int, default=0, help="index of the branch point in day.json")
    ap.add_argument("--controller", default="persistence",
                    help="traffic: persistence, simulator, fixed_time, max_pressure; power and water: persistence, "
                         "first_legal")
    ap.add_argument("--decisions", type=int, default=32, help="traffic: decisions under control")
    ap.add_argument("--assets", default="assets", help="traffic: directory of the CoLight files")
    ap.add_argument("--work", default="work_interact", help="traffic: directory for the day's flow file")
    ap.add_argument("--grid2op-data", default=None, help="power: directory holding the Grid2Op environment")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg["domain"] not in CONTROLLERS:
        raise SystemExit(f"unknown domain {cfg['domain']!r} in {a.config}")
    if a.controller not in CONTROLLERS[cfg["domain"]]:
        raise SystemExit(f"--controller {a.controller!r} is not a {cfg['domain']} controller; valid names: "
                         f"{', '.join(CONTROLLERS[cfg['domain']])}")
    rec = traffic_episode(cfg, a) if cfg["domain"] == "traffic" else switching_episode(cfg, a)
    print(json.dumps(rec, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
