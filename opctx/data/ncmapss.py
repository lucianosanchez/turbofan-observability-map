"""N-CMAPSS preprocessing: raw .h5 -> one observation per flight.

The N-CMAPSS HDF5 files (Arias Chao et al., 2021) store 1 Hz within-flight
samples in the blocks W (operating conditions), X_s (measured signals), X_v
(virtual sensors), T (engine health parameters), Y (RUL) and A (auxiliary:
unit, cycle, Fc, hs), each split into ``dev`` and ``test``.

Each flight is reduced to a few observations taken at different operating
points. Two samplings are available: by power level (the samples of the whole
flight are ranked by throttle resolver angle, TRA, and split into groups of
equal size, from the lowest to the highest power, takeoff included), or by time
(the airborne part is split into equal consecutive segments). Each group is
averaged. The engine health parameters (T) and the virtual sensors (X_v) are
not read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# Canonical variable names (used as a fallback if the file omits *_var blocks).
_DEFAULT_VARS = {
    "W_var": ["alt", "Mach", "TRA", "T2"],
    "X_s_var": ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24",
                "Ps30", "P40", "P50", "Nf", "Nc", "Wf"],
    "X_v_var": ["T40", "P30", "P45", "W21", "W22", "W25", "W31", "W32",
                "W48", "W50", "SmFan", "SmLPC", "SmHPC", "phi"],
    "T_var": ["fan_eff_mod", "fan_flow_mod", "LPC_eff_mod", "LPC_flow_mod",
              "HPC_eff_mod", "HPC_flow_mod", "HPT_eff_mod", "HPT_flow_mod",
              "LPT_eff_mod", "LPT_flow_mod"],
    "A_var": ["unit", "cycle", "Fc", "hs"],
}

# Final column order, matching the existing storage/undersampling CSVs.
_COLUMN_ORDER = (
    _DEFAULT_VARS["W_var"]
    + _DEFAULT_VARS["X_s_var"]
    + _DEFAULT_VARS["X_v_var"]
    + _DEFAULT_VARS["T_var"]
    + ["RUL", "unit", "cycle", "Fc", "hs"]
)


def _decode_varnames(h5, key: str) -> List[str]:
    if key not in h5:
        return _DEFAULT_VARS[key]
    arr = np.array(h5[key])
    names = []
    for x in arr.ravel():
        if isinstance(x, bytes):
            names.append(x.decode("utf-8"))
        else:
            names.append(str(x))
    return names


def _toc_indices(alt: np.ndarray, unit: np.ndarray, cycle: np.ndarray,
                 toc_frac: float) -> np.ndarray:
    """Return the global row index of the top-of-climb sample of each flight.

    A flight is a unique (unit, cycle) pair. TOC is the first row whose
    altitude reaches ``toc_frac`` of that flight's maximum altitude.
    """
    order = np.lexsort((cycle, unit))           # group flights contiguously
    u_sorted = unit[order]
    c_sorted = cycle[order]
    a_sorted = alt[order]

    # Boundaries of each (unit, cycle) group within the sorted arrays.
    keys = u_sorted * (cycle.max() + 1.0) + c_sorted
    change = np.nonzero(np.diff(keys))[0] + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(keys)]))

    toc = np.empty(len(starts), dtype=np.int64)
    for i, (s, e) in enumerate(zip(starts, ends)):
        seg = a_sorted[s:e]
        thr = toc_frac * float(seg.max())
        local = int(np.argmax(seg >= thr))      # first index reaching threshold
        toc[i] = order[s + local]
    return np.sort(toc)


def _take_rows(ds, sel: np.ndarray, chunk: int = 1_000_000) -> np.ndarray:
    """Rows ``sel`` (sorted) of a 2-D HDF5 dataset, read sequentially in chunks.

    Equivalent to ``ds[sel, :]`` but much faster than HDF5 point selection when
    ``sel`` has thousands of scattered rows.
    """
    sel = np.asarray(sel, dtype=np.int64)
    out = np.empty((len(sel), ds.shape[1]), dtype=ds.dtype)
    k = 0
    for start in range(0, ds.shape[0], chunk):
        stop = min(ds.shape[0], start + chunk)
        lo, hi = np.searchsorted(sel, start), np.searchsorted(sel, stop)
        if hi > lo:
            out[k:k + hi - lo] = ds[start:stop][sel[lo:hi] - start]
            k += hi - lo
    return out


def _read_split(h5, split: str, toc_frac: float) -> pd.DataFrame:
    """Extract one TOC row per flight from a dev/test split."""
    a_key = f"A_{split}"
    if a_key not in h5:
        return pd.DataFrame()

    a_names = _decode_varnames(h5, "A_var")
    A = np.array(h5[a_key])
    a_df = pd.DataFrame(A, columns=a_names)
    unit = a_df["unit"].to_numpy(dtype=float)
    cycle = a_df["cycle"].to_numpy(dtype=float)

    w_names = _decode_varnames(h5, "W_var")
    alt_col = w_names.index("alt")
    alt = np.array(h5[f"W_{split}"][:, alt_col])

    sel = _toc_indices(alt, unit, cycle, toc_frac)

    blocks: Dict[str, Tuple[str, List[str]]] = {
        "W": (f"W_{split}", w_names),
        "X_s": (f"X_s_{split}", _decode_varnames(h5, "X_s_var")),
        "X_v": (f"X_v_{split}", _decode_varnames(h5, "X_v_var")),
    }

    out: Dict[str, np.ndarray] = {}
    for _, (dkey, names) in blocks.items():
        if dkey not in h5:
            continue
        data = _take_rows(h5[dkey], sel)
        for j, nm in enumerate(names):
            out[nm] = data[:, j]

    # RUL (Y) and auxiliary
    if f"Y_{split}" in h5:
        out["RUL"] = np.array(h5[f"Y_{split}"])[sel, 0]
    for nm in a_names:
        out[nm] = a_df[nm].to_numpy()[sel]

    return pd.DataFrame(out)


def _read_split_multi(h5, split: str, n_obs: int, airborne_frac: float,
                      chunk: int = 1_000_000, order_by: str = "time") -> pd.DataFrame:
    """Several observations per flight, taken at different operating points.

    ``order_by="time"``: the airborne samples of a flight (altitude at or above
    ``airborne_frac`` of the flight maximum) are split, in time order, into
    ``n_obs`` consecutive segments of equal length (climb, cruise, descent).
    ``order_by="TRA"``: all the samples of the flight are ranked by throttle
    resolver angle (ties broken by time) and split into ``n_obs`` groups of
    equal size, from the lowest power to the highest (takeoff). Each group is
    replaced by its mean. RUL, unit, cycle, flight class and health state are
    constant within a flight.
    """
    a_key = f"A_{split}"
    if a_key not in h5:
        return pd.DataFrame()
    a_names = _decode_varnames(h5, "A_var")
    A = np.array(h5[a_key])
    unit = A[:, a_names.index("unit")].astype(float)
    cycle = A[:, a_names.index("cycle")].astype(float)
    keys = unit * (cycle.max() + 1.0) + cycle
    uniq, inv = np.unique(keys, return_inverse=True)
    nf = len(uniq)

    w_names = _decode_varnames(h5, "W_var")
    if order_by == "time":
        alt = np.array(h5[f"W_{split}"][:, w_names.index("alt")], dtype=float)
        fmax = np.full(nf, -np.inf)
        np.maximum.at(fmax, inv, alt)
        mask = alt >= airborne_frac * fmax[inv]
        del alt
        key = None
    elif order_by == "TRA":
        mask = np.ones(len(inv), dtype=bool)
        key = np.array(h5[f"W_{split}"][:, w_names.index("TRA")], dtype=float)
    else:
        raise ValueError(f"unknown order_by '{order_by}'")

    # Rank of every selected sample within its flight: by time (rows are in
    # time order) or by TRA, ties broken by time.
    idx = np.flatnonzero(mask)
    f_of = inv[idx]
    order = (np.argsort(f_of, kind="stable") if key is None
             else np.lexsort((key[idx], f_of)))
    f_sorted = f_of[order]
    starts = np.r_[0, np.flatnonzero(np.diff(f_sorted)) + 1]
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(f_sorted)]))
    rank = np.empty(len(idx), dtype=np.int64)
    rank[order] = np.arange(len(idx)) - run_start
    n_air = np.bincount(f_of, minlength=nf)
    seg = np.minimum((rank * n_obs) // np.maximum(n_air[f_of], 1), n_obs - 1)
    group = np.full(len(mask), -1, dtype=np.int64)
    group[idx] = f_of * n_obs + seg
    ng = nf * n_obs
    count = np.bincount(group[idx], minlength=ng).astype(float)
    count[count == 0] = np.nan

    first = np.full(nf, -1, dtype=np.int64)
    o2 = np.argsort(inv, kind="stable")
    st2 = np.r_[0, np.flatnonzero(np.diff(inv[o2])) + 1]
    first[inv[o2][st2]] = o2[st2]

    out: Dict[str, np.ndarray] = {}
    blocks = [(f"W_{split}", w_names), (f"X_s_{split}", _decode_varnames(h5, "X_s_var"))]
    for dkey, names in blocks:
        ds = h5[dkey]
        sums = np.zeros((ng, ds.shape[1]))
        for start in range(0, ds.shape[0], chunk):
            stop = min(ds.shape[0], start + chunk)
            g = group[start:stop]
            m = g >= 0
            if not m.any():
                continue
            block = np.asarray(ds[start:stop], dtype=float)[m]
            for j in range(ds.shape[1]):
                sums[:, j] += np.bincount(g[m], weights=block[:, j], minlength=ng)
        for j, nm in enumerate(names):
            out[nm] = sums[:, j] / count
    fl = np.repeat(np.arange(nf), n_obs)
    if f"Y_{split}" in h5:
        out["RUL"] = np.asarray(h5[f"Y_{split}"][:, 0])[first][fl]
    for j, nm in enumerate(a_names):
        out[nm] = A[first, j][fl]
    out["obs"] = np.tile(np.arange(n_obs), nf)
    out["n_samples"] = count
    df = pd.DataFrame(out)
    return df[np.isfinite(df["n_samples"])].reset_index(drop=True)


def preprocess_h5(h5_path: str | Path, out_csv: str | Path,
                  toc_frac: float = 0.99, mode: str = "multi",
                  n_obs: int = 10, airborne_frac: float = 0.1,
                  order_by: str = "time") -> Path:
    """Convert an N-CMAPSS .h5 file to a CSV of per-flight observations.

    ``mode="multi"``: ``n_obs`` observations per flight at different
    operating points, by time or by power level (see :func:`_read_split_multi`). ``mode="toc"``: one
    observation per flight, the first sample reaching ``toc_frac`` of the
    flight's maximum altitude. ``dev`` and ``test`` splits are concatenated;
    if their unit ids overlap, the test units are offset to remain distinct.
    """
    import h5py

    h5_path = Path(h5_path)
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        if mode == "multi":
            dev = _read_split_multi(h5, "dev", n_obs, airborne_frac, order_by=order_by)
            test = _read_split_multi(h5, "test", n_obs, airborne_frac, order_by=order_by)
        elif mode == "toc":
            dev = _read_split(h5, "dev", toc_frac)
            test = _read_split(h5, "test", toc_frac)
        else:
            raise ValueError(f"unknown N-CMAPSS snapshot mode '{mode}'")

    frames = [f for f in (dev, test) if not f.empty]
    if not frames:
        raise RuntimeError(f"No dev/test blocks found in {h5_path}")

    if len(frames) == 2 and not dev.empty and not test.empty:
        overlap = set(dev["unit"]) & set(test["unit"])
        if overlap:
            test = test.copy()
            test["unit"] = test["unit"] + dev["unit"].max()

    df = pd.concat(frames, ignore_index=True)
    cols = [c for c in _COLUMN_ORDER if c in df.columns]
    extra = [c for c in df.columns if c not in cols]
    df = df[cols + extra]
    sort = ["unit", "cycle", "obs"] if "obs" in df.columns else ["unit", "cycle"]
    df = df.sort_values(sort).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    return out_csv


def load_csv(csv_path: str | Path) -> pd.DataFrame:
    """Load a TOC-undersampled N-CMAPSS CSV."""
    return pd.read_csv(csv_path)
