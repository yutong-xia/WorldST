"""Generate WorldST days from a generation configuration.

    PYTHONPATH=src python -m worldst.generate --config configs/generation/worldst_w40.yaml --day-seed 20001 --out out/WorldST-W40

Each day is written to OUT/day_<seed>/ (day.json and replays/<replay_id>.npz|.json) and OUT/index.csv is refreshed.
`--only` restricts generation to replays whose identifiers match the given patterns (the baseline always runs, since it
fixes the branch points); the day record then lists the patterns under `partial`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .common import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="configs/generation/worldst_<subset>.yaml")
    ap.add_argument("--day-seed", type=int, nargs="+", required=True, help="one or more day seeds of the configuration")
    ap.add_argument("--out", required=True, help="output directory of the subset")
    ap.add_argument("--workers", type=int, default=None, help="parallel replays (default: CPU count)")
    ap.add_argument("--resume", action="store_true", help="skip replays already stored (never overwrites)")
    ap.add_argument("--only", nargs="+", default=None, help="replay-id patterns to generate, e.g. 'd*__dur_d2'")
    ap.add_argument("--assets", default="assets", help="traffic: directory of the CoLight files (worldst.fetch_assets)")
    ap.add_argument("--grid2op-data", default=None,
                    help="power: directory holding the Grid2Op environment (default: Grid2Op's own data directory)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    code = 0
    for seed in a.day_seed:
        if cfg["domain"] == "traffic":
            from .traffic.generate import generate
            rc = generate(cfg, seed, Path(a.out), Path(a.assets), a.workers, a.resume, a.only)
        else:
            from .switching.generate import generate
            rc = generate(cfg, seed, Path(a.out), a.workers, a.resume, a.only, a.grid2op_data)
        code = code or rc
    return code


if __name__ == "__main__":
    sys.exit(main())
