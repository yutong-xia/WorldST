"""Replay consistency checks of stored days (no simulator).

    PYTHONPATH=src python -m worldst.check out/WorldST-W40/day_20001

Traffic days: repeats, shared prefixes, demand record, state hashes, plan fidelity and the snapshot audit; power and
water days: repeats, the prefix up to every branch point and the Record trajectories when stored. Reads only; `--report FILE` saves the per-item results.
Exits non-zero when any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def check_day(ddir: Path, require_record: bool = False) -> dict:
    day = json.loads((Path(ddir) / "day.json").read_text())
    if "clock" in day and "flow" in day:
        from .traffic.checks import run_checks
        return run_checks(Path(ddir))
    from .switching.checks import run_checks as run_switching_checks
    return run_switching_checks(Path(ddir), require_record)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("days", nargs="+", help="day directories (OUT/day_<seed>)")
    ap.add_argument("--report", default=None, help="write the per-item results of every day to this JSON file")
    ap.add_argument("--require-record", action="store_true",
                    help="power and water days: fail when the Record trajectories are not stored")
    a = ap.parse_args()
    ok, report = True, {}
    for d in a.days:
        res = check_day(Path(d), a.require_record)
        report[str(d)] = res
        summary = {k: "not included" if "not included" in v.get("status", "") and v["n"] == 0 and v["pass"]
                   else f"{'PASS' if v['pass'] else 'FAIL'} ({v.get('n', '-')})" for k, v in res["checks"].items()}
        print(f"{d}: {'PASS' if res['pass'] else 'FAIL'} {summary}")
        ok &= bool(res["pass"])
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
