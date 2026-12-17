"""Residuals of the gas-path signals and shared numerical helpers.

* ``healthy_model``: a model of the healthy engine, quadratic in the
  standardized operating variables, fitted on the observations of the first
  cycles of the training units; ``residual_units`` subtracts it from the signals.
* ``degradation_level``: D, 0 before the reference onset of degradation and
  rising linearly to 1 at failure (training units only).
* ``drift``: exponentially weighted mean, in cycles, of the deviations of a
  unit's residuals from its early baseline (every prediction at cycle t uses
  only observations up to t).
* ``fit_head`` / ``predict_head``: ridge regression of the remaining useful life
  on standardized features.
* ``unit_folds``: cross-validation folds by units, so that no unit contributes
  to both the fit and the evaluation of a fold.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from .data.observations import Unit


def op_stats(units: Sequence[Unit]) -> Tuple[np.ndarray, np.ndarray]:
    o = np.vstack([u.op for u in units])
    sd = o.std(0)
    return o.mean(0), np.where(sd > 1e-12, sd, 1.0)


def _poly2(o: np.ndarray) -> np.ndarray:
    n, p = o.shape
    cols = [np.ones(n)] + [o[:, i] for i in range(p)]
    cols += [o[:, i] * o[:, j] for i in range(p) for j in range(i, p)]
    return np.column_stack(cols)


def healthy_model(units: Sequence[Unit], healthy_cycles: int):
    """Quadratic model of each signal on the operating descriptors, fitted with
    the observations of the first ``healthy_cycles`` cycles of the units."""
    mean, std = op_stats(units)
    O, S = [], []
    for u in units:
        m = u.obs_cycle < healthy_cycles
        O.append((u.op[m] - mean) / std)
        S.append(u.sig[m])
    A = _poly2(np.vstack(O))
    coef, *_ = np.linalg.lstsq(A, np.vstack(S), rcond=None)
    return mean, std, coef


def residual_units(units: Sequence[Unit], model) -> List[Unit]:
    from dataclasses import replace
    mean, std, coef = model
    return [replace(u, sig=u.sig - _poly2((u.op - mean) / std) @ coef) for u in units]


def unit_folds(n_units: int, n_folds: int) -> List[List[int]]:
    n_folds = min(n_folds, n_units)
    return [list(range(f, n_units, n_folds)) for f in range(n_folds)]


def ridge_solve(G: np.ndarray, b: np.ndarray, lam: float) -> np.ndarray:
    P = lam * np.eye(G.shape[0])
    P[0, 0] = 0.0
    return np.linalg.solve(G + P, b)


def standardize(X: List[np.ndarray], mean=None, scale=None):
    if mean is None:
        A = np.vstack(X)
        mean = A.mean(0)
        sd = A.std(0)
        scale = np.where(sd > 1e-12, sd, 1.0)
        mean[0], scale[0] = 0.0, 1.0           # intercept untouched
    return [(x - mean) / scale for x in X], mean, scale


def post_mae(pred: np.ndarray, y: np.ndarray, post: np.ndarray) -> float:
    if not post.any():
        return float("nan")
    return float(np.mean(np.abs(pred[post] - y[post])))


def degradation_level(u: Unit) -> np.ndarray:
    """Training-only degradation proxy of each observation: 0 before the onset,
    rising linearly to 1 at failure."""
    T = u.n_cycles
    on = u.onset if u.onset is not None else T
    return np.clip(u.obs_cycle - on, 0, None) / max(T - on, 1)


def drift(u: Unit, r: np.ndarray, a: np.ndarray, baseline_cycles: int, rho: float):
    """Drift F (T, p), weights W (T,), baseline b (p,) for labels a (n,) in [0, 1]."""
    T, p = u.n_cycles, r.shape[1]
    early = u.obs_cycle < baseline_cycles
    wa = a[early]
    b = (wa[:, None] * r[early]).sum(0) / wa.sum() if wa.sum() >= 2 else np.zeros(p)
    num = np.zeros((T, p)); den = np.zeros(T)
    np.add.at(num, u.obs_cycle, a[:, None] * (r - b))
    np.add.at(den, u.obs_cycle, a)
    N = lfilter([1.0], [1.0, -rho], num, axis=0)
    W = lfilter([1.0], [1.0, -rho], den)
    F = np.zeros((T, p))
    ok = W > 1e-9
    F[ok] = N[ok] / W[ok, None]
    return F, W, b


def fit_head(X, Y, lam, mean=None, scale=None):
    Xs, mean, scale = standardize(X, mean, scale)
    G = sum(x.T @ x for x in Xs); bvec = sum(x.T @ y for x, y in zip(Xs, Y))
    w = ridge_solve(G, bvec, lam)
    return w, mean, scale


def predict_head(X, w, mean, scale):
    Xs, _, _ = standardize(X, mean, scale)
    return [np.clip(x @ w, 0.0, None) for x in Xs]
