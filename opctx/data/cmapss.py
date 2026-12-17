"""C-MAPSS loading.

The C-MAPSS turbofan files (FD001-FD004) are space-separated text with columns:
unit, cycle, three operating settings and 21 sensors. FD002 and FD004 run under
six known operating conditions, recovered here by grouping the three settings
(they are separated without ambiguity); the condition is used to define the
strata of the real-noise experiments. FD001 and FD003 run under one.

C-MAPSS has no health-state signal: RUL is capped at ``rul_max`` (the usual
piecewise-linear target) and the reference onset is n_cycles - rul_max. Only the
training files, which contain complete run-to-failure trajectories, are used.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# Standard C-MAPSS sensor names (sensor_1 .. sensor_21).
_SENSOR_NAMES = [
    "T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr",
    "Ps30", "phi", "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd",
    "PCNfR_dmd", "W31", "W32",
]
_COLUMNS = ["unit", "cycle", "op1", "op2", "op3"] + [f"sensor_{i}" for i in range(1, 22)]

_N_REGIMES = 6  # FD002 / FD004 operating regimes


_SUBSET_REGIMES = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def _regime_labels(df: pd.DataFrame, n_regimes: int = _N_REGIMES,
                   seed: int = 42) -> np.ndarray:
    """Discrete operating-regime labels from the three operating settings.

    The number of regimes is the *known* number of operating conditions for the
    subset (1 for FD001/FD003, 6 for FD002/FD004); with a single condition all
    cycles share one label (no spurious clustering)."""
    if n_regimes <= 1:
        return np.zeros(len(df), dtype=float)
    X = df[["op1", "op2", "op3"]].to_numpy(dtype=float)
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=seed)
    return km.fit_predict(X).astype(float)


def load_subset(cmapss_dir: str | Path, subset: str,
                rul_max: float = 125.0, seed: int = 42) -> pd.DataFrame:
    """Load and canonicalize one C-MAPSS subset (e.g. ``FD002``) for training.

    Only the run-to-failure *train* trajectories are used (the test set provides
    a single RUL per unit, not full trajectories). Returns a tidy DataFrame with
    canonical gas-path names plus ``RUL``, ``hs``, ``Fc`` (regime), and a
    surrogate ``P24``.
    """
    cmapss_dir = Path(cmapss_dir)
    train_path = cmapss_dir / f"train_{subset}.txt"
    if not train_path.exists():
        raise FileNotFoundError(f"missing {train_path}")

    raw = pd.read_csv(train_path, sep=r"\s+", header=None)
    raw = raw.iloc[:, : len(_COLUMNS)]
    raw.columns = _COLUMNS

    # Rename sensors to canonical gas-path names.
    rename = {f"sensor_{i+1}": _SENSOR_NAMES[i] for i in range(21)}
    raw = raw.rename(columns=rename)

    # Surrogate compressor-inlet pressure (not used by the study).
    raw["P24"] = raw["P2"]

    # Operating condition labels; the number of conditions is the known one
    # for this subset.
    n_reg = _SUBSET_REGIMES.get(subset.upper(), _N_REGIMES)
    raw["Fc"] = _regime_labels(raw, n_regimes=n_reg, seed=seed)

    # Piecewise-linear RUL + synthesized health state / onset.
    frames = []
    for unit, g in raw.groupby("unit"):
        g = g.sort_values("cycle").copy()
        n = len(g)
        life = n - g["cycle"].to_numpy() + g["cycle"].min()  # cycles to failure
        rul = np.minimum(life - 1, rul_max)
        g["RUL"] = rul
        onset = max(int(n - rul_max), 0)
        hs = np.ones(n)
        hs[onset:] = 0.0
        g["hs"] = hs
        frames.append(g)
    return pd.concat(frames, ignore_index=True)
