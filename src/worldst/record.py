"""Generate Record behaviour trajectories of a power or water day (traffic days carry theirs from `worldst.generate`).

    PYTHONPATH=src python -m worldst.record --config configs/generation/worldst_w40.yaml \
        --day-dir out/WorldST-W40/day_20001 --policy random pressure_aware low_demand

Each policy's closed-loop trajectory is stored as replays/behaviour_<policy>.npz|.json in the day directory, with the
outages it started (`holds`: unit, first native step, end step) and its per-decision log. OUT/index.csv is rewritten
from every replay sidecar afterwards, so it lists the Record trajectories too.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/generation/worldst_<subset>.yaml (power or water)")
    ap.add_argument("--day-dir", required=True, help="a generated day (OUT/day_<seed>)")
    ap.add_argument("--policy", nargs="+", required=True, help="no_action, random, security_aware (power), "
                                                               "pressure_aware (water), low_demand")
    ap.add_argument("--grid2op-data", default=None, help="power: directory holding the Grid2Op environment")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if cfg["domain"] == "traffic":
        raise SystemExit("traffic Record trajectories are generated with each day (replays/behaviour_*)")
    from .switching import interact as E
    from .switching import store as S
    from .switching.record import run_source
    world = E.World(cfg, E.metric_config_for(cfg), a.grid2op_data)
    ddir = Path(a.day_dir)
    doc = json.loads((ddir / "day.json").read_text())
    day = next(r for r in cfg["days"] if int(r["seed"]) == int(doc["day"]["seed"]))
    base = S.read_replay(ddir, "baseline")[0]
    for policy in a.policy:
        src = run_source(world, day, base, policy)
        rid = f"behaviour_{policy}"
        meta = {"replay_id": rid, "day_seed": int(day["seed"]), "domain": cfg["domain"], "kind": "behaviour",
                "policy": policy, "holds": src["holds"], "log": src["log"], "outcome": src["outcome"]}
        S.write_replay(ddir, {**src["arrays"], "command_step": src["command"]}, meta)
        print(f"{rid}: {len(src['holds'])} outages, {src['outcome']['class']}")
    out = ddir.parent if ddir.name else ddir.resolve().parent
    print(S.write_index(out))          # the index lists every replay sidecar of the subset, the new Record ones included
    return 0


if __name__ == "__main__":
    sys.exit(main())
