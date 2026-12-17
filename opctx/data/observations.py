"""Per-unit observation tables.

A :class:`Unit` holds the observations of one engine. A cycle (flight) may
contribute one observation (C-MAPSS) or several taken at different operating
points (N-CMAPSS). Each observation has operating descriptors and gas-path
signals; RUL and health state are per cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class Unit:
    unit: int
    n_cycles: int
    obs_cycle: np.ndarray            # (n_obs,) cycle index 0..n_cycles-1, non-decreasing
    op: np.ndarray                   # (n_obs, p_o) operating descriptors
    sig: np.ndarray                  # (n_obs, p_s) gas-path signals
    known: Optional[np.ndarray]      # (n_obs,) known operating condition, if any
    rul: np.ndarray                  # (n_cycles,) remaining useful life
    onset: Optional[int]             # reference onset of abnormal degradation


def build_units(df: pd.DataFrame, op_vars: List[str], sig_vars: List[str],
                known_col: Optional[str] = None) -> List[Unit]:
    """Build units from a tidy table with columns unit, cycle, [obs], RUL, hs."""
    missing = [c for c in op_vars + sig_vars if c not in df.columns]
    if missing:
        raise KeyError(f"missing columns: {missing}")
    sort = ["unit", "cycle"] + (["obs"] if "obs" in df.columns else [])
    df = df.sort_values(sort)
    units = []
    for uid, g in df.groupby("unit", sort=True):
        cycles = np.unique(g["cycle"].to_numpy())
        ci = np.searchsorted(cycles, g["cycle"].to_numpy())
        first = np.r_[0, np.flatnonzero(np.diff(ci)) + 1]
        rul = g["RUL"].to_numpy(dtype=float)[first]
        onset = None
        if "hs" in g.columns:
            hs = g["hs"].to_numpy(dtype=float)[first]
            ch = np.flatnonzero(hs != hs[0])
            onset = int(ch[0]) if ch.size else None
        known = None
        if known_col is not None and known_col in g.columns:
            known = g[known_col].to_numpy(dtype=float)
        units.append(Unit(
            unit=int(uid), n_cycles=len(cycles), obs_cycle=ci.astype(np.int64),
            op=g[op_vars].to_numpy(dtype=float), sig=g[sig_vars].to_numpy(dtype=float),
            known=known, rul=rul, onset=onset))
    return units
