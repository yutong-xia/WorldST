"""Download the CoLight road layouts and flow files the traffic subsets use, at the pinned repository revision, and
check every file.

    PYTHONPATH=src python -m worldst.fetch_assets --out assets
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .traffic.assets import fetch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="assets", help="destination directory (keeps the repository's data/ layout)")
    ap.add_argument("--scenario", default=None, choices=["Hangzhou_4_4", "NewYork_28_7"], help="one scenario only")
    a = ap.parse_args()
    for path in fetch(Path(a.out), a.scenario):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
