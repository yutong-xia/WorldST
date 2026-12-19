"""The predictor interface shared by the Interact and the evaluator, and a reference predictor.

A predictor is any object with `predict(history, plans) -> dict[str, ndarray]`:

* traffic: `history` = {"lane_count", "lane_wait": (90, N, 12), "phase": (90, N), "frame_t": (90,)}, the 15 minutes
  up to the current time; `plans` (K, H, N) int8 commands per 30 s decision (-1 follows the fixed cycle, 1..8 holds
  that phase); returns {"lane_count", "lane_wait": (K, 3H, N, 12)}, one row per 10 s frame after the current time;
* power: `history` = {"rho_pct", "line_status": (288, L), "served_load_mw": (288,), "command": (288, L),
  "frame_t": (288,)}; `plans` (K, F, L) per-frame commands (1 = line out); returns {"rho_pct": (K, F, L) in % of the
  thermal limit, "served_load_mw": (K, F)};
* water: `history` = {"flow_lps", "link_status", "command": (96, P), "frame_t": (96,)}; `plans` (K, F, P) per-frame
  commands (1 = pipe closed); returns {"flow_lps": (K, F, P)} in L/s.
"""
from __future__ import annotations

from typing import Any

import numpy as np

OUTPUTS = {"traffic": ("lane_count", "lane_wait"), "power": ("rho_pct", "served_load_mw"), "water": ("flow_lps",)}


def domain_of(history: dict[str, Any]) -> str:
    return "traffic" if "lane_wait" in history else ("power" if "rho_pct" in history else "water")


class Persistence:
    """Reference predictor that ignores the plan: every candidate's future repeats the last observed frame."""

    def predict(self, history: dict[str, np.ndarray], plans: np.ndarray) -> dict[str, np.ndarray]:
        dom = domain_of(history)
        k = int(plans.shape[0])
        frames = 3 * int(plans.shape[1]) if dom == "traffic" else int(plans.shape[1])
        out = {}
        for key in OUTPUTS[dom]:
            last = np.nan_to_num(np.asarray(history[key], dtype=np.float64)[-1])
            out[key] = np.broadcast_to(last, (k, frames) + last.shape).copy()
        return out
