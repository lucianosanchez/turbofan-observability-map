"""Reference prognostic models: "clock" and "normalized".

* ``clock``: ridge regression of the remaining useful life on [1, t/100].
* ``normalized``: ridge regression on [1, t/100, drift of every signal], the
  drift being the exponentially weighted deviation of the residuals of the
  healthy-engine model from the unit's early baseline, with every period of
  operation mixed (no observability map).

``fit_subset`` fits both on the training units of a subset and estimates their
post-onset error by a nested cross-validation by units; ``reference`` in the
command-line interface writes them to ``results/reference``. The observability
study (``obsstudy``) compares its models with these references.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import lfilter

from . import study as S
from .data.observations import Unit
from .residuals import (healthy_model, post_mae, residual_units, ridge_solve, standardize,
                        unit_folds)

BIG = 1e9
REFERENCE = ("clock", "normalized")


# ---------------------------------------------------------------------------
# Design of the ridge head
# ---------------------------------------------------------------------------

def state_features(u: Unit, z: np.ndarray, K: int, baseline_cycles: int,
                   half_life: float, baseline: str = "unit") -> np.ndarray:
    """Per-cycle smoothed deviations from the unit's baseline, by group, (T, K*p_s).

    The reference models use a single group (K = 1, every observation). The
    baseline is the mean of all the unit's observations during its first
    ``baseline_cycles`` cycles (``baseline="unit"``). The value at cycle t is an
    exponentially weighted mean, in cycles, of the deviations of the
    observations up to t: weight 0.5 ** ((t - c) / half_life) for an
    observation of cycle c.
    """
    T, p = u.n_cycles, u.sig.shape[1]
    F = np.zeros((T, K * p))
    rho = 0.5 ** (1.0 / half_life)
    early = u.obs_cycle < baseline_cycles
    unit_base = u.sig[early].mean(0) if early.sum() >= 2 else None
    for k in range(K):
        idx = np.flatnonzero(z == k)
        if baseline == "unit":
            if unit_base is None or len(idx) == 0:
                continue
            base = unit_base
        else:
            base_idx = idx[u.obs_cycle[idx] < baseline_cycles]
            if len(base_idx) < 2:
                continue
            base = u.sig[base_idx].mean(0)
        cyc = u.obs_cycle[idx]
        dev = u.sig[idx] - base
        sums = np.zeros((T, p))
        np.add.at(sums, cyc, dev)
        cnt = np.bincount(cyc, minlength=T).astype(float)
        num = lfilter([1.0], [1.0, -rho], sums, axis=0)
        den = lfilter([1.0], [1.0, -rho], cnt)
        ok = den > 0
        F[ok, k * p:(k + 1) * p] = num[ok] / den[ok, None]
    return F


@dataclass
class Design:
    X: List[np.ndarray]               # per unit (T, 2 + K*p)
    y: List[np.ndarray]
    post: List[np.ndarray]            # bool masks, cycles at or after onset
    G: List[np.ndarray] = field(default_factory=list)
    b: List[np.ndarray] = field(default_factory=list)
    mean: Optional[np.ndarray] = None
    scale: Optional[np.ndarray] = None


def raw_design(units: Sequence[Unit], labels: Sequence[np.ndarray], K: int,
               baseline_cycles: int, half_life: float, baseline: str = "unit"
               ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    X, y, post = [], [], []
    for u, z in zip(units, labels):
        F = state_features(u, z, K, baseline_cycles, half_life, baseline)
        t = np.arange(u.n_cycles) / 100.0
        X.append(np.column_stack([np.ones(u.n_cycles), t, F]))
        y.append(u.rul.astype(float))
        m = np.zeros(u.n_cycles, dtype=bool)
        if u.onset is not None:
            m[u.onset:] = True
        post.append(m)
    return X, y, post


def make_design(units, labels, K, baseline_cycles, half_life, mean=None, scale=None,
                baseline: str = "unit") -> Design:
    X, y, post = raw_design(units, labels, K, baseline_cycles, half_life, baseline)
    Xs, mean, scale = standardize(X, mean, scale)
    d = Design(X=Xs, y=y, post=post, mean=mean, scale=scale)
    d.G = [x.T @ x for x in Xs]
    d.b = [x.T @ yy for x, yy in zip(Xs, y)]
    return d


def fold_weights(d: Design, cols: Sequence[int], train_idx: Sequence[int], lam: float):
    cols = np.asarray(cols)
    G = sum(d.G[i][np.ix_(cols, cols)] for i in train_idx)
    b = sum(d.b[i][cols] for i in train_idx)
    return ridge_solve(G, b, lam)


def cv_predictions(d: Design, cols: Sequence[int], folds, lam: float) -> List[np.ndarray]:
    n = len(d.X)
    out: List[Optional[np.ndarray]] = [None] * n
    cols = np.asarray(cols)
    for held in folds:
        train = [i for i in range(n) if i not in held]
        w = fold_weights(d, cols, train, lam)
        for i in held:
            out[i] = np.clip(d.X[i][:, cols] @ w, 0.0, None)
    return out


def cv_unit_errors(d: Design, cols: Sequence[int], folds, lam: float) -> np.ndarray:
    preds = cv_predictions(d, cols, folds, lam)
    errs = np.array([post_mae(p, y, m) for p, y, m in zip(preds, d.y, d.post)])
    return errs[np.isfinite(errs)]


def state_cols(k: int, p: int) -> List[int]:
    return list(range(2 + k * p, 2 + (k + 1) * p))


def columns(kept: Sequence[int], p: int) -> List[int]:
    return [0, 1] + sum((state_cols(k, p) for k in kept), [])



# ---------------------------------------------------------------------------
# Fitted reference model
# ---------------------------------------------------------------------------

@dataclass
class ReferenceModel:
    name: str
    cols: List[int]
    w: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    cv_error: float
    oof: List[np.ndarray]             # out-of-fold predictions on the training units
    info: dict
    baseline: str = "unit"
    healthy: Optional[tuple] = None   # healthy-engine model (signals -> residuals)

    def predict(self, units: Sequence[Unit], baseline_cycles: int, half_life: float) -> List[np.ndarray]:
        labels = [np.zeros(len(u.obs_cycle), dtype=np.int64) for u in units]
        if self.healthy is not None:
            units = residual_units(units, self.healthy)
        d = make_design(units, labels, 1, baseline_cycles, half_life, self.mean,
                        self.scale, self.baseline)
        return [np.clip(x[:, self.cols] @ self.w, 0.0, None) for x in d.X]


def fit_model(name: str, units: Sequence[Unit], folds, baseline_cycles: int,
              half_life: float, lam: float, use_signals: bool,
              healthy: Optional[tuple] = None, baseline: str = "unit") -> ReferenceModel:
    """Fit a reference model. ``use_signals=False`` gives the clock model;
    with ``healthy`` the drift is computed on the residuals of that model."""
    labels = [np.zeros(len(u.obs_cycle), dtype=np.int64) for u in units]
    sig_units = residual_units(units, healthy) if healthy is not None else units
    d = make_design(sig_units, labels, 1, baseline_cycles, half_life, baseline=baseline)
    p = units[0].sig.shape[1]
    kept = [0] if use_signals else []
    cols = columns(kept, p)
    cv_units = cv_unit_errors(d, cols, folds, lam)
    err = float(cv_units.mean()) if cv_units.size else BIG
    oof = cv_predictions(d, cols, folds, lam)
    w = fold_weights(d, cols, list(range(len(units))), lam)
    return ReferenceModel(name=name, cols=cols, w=w, mean=d.mean, scale=d.scale, cv_error=err,
                          oof=oof, info={"cv_units": cv_units}, baseline=baseline,
                          healthy=healthy)


# ---------------------------------------------------------------------------
# Study: fit on the training units, nested cross-validation by units
# ---------------------------------------------------------------------------

def fit_all(cfg, name: str, train: List[Unit]):
    m, b = cfg.model, S.bench(cfg, name)
    folds = unit_folds(len(train), m.folds)
    hm = healthy_model(train, m.healthy_cycles)
    args = dict(units=train, folds=folds, baseline_cycles=b.baseline_cycles,
                half_life=b.half_life, lam=m.lam)
    return {"clock": fit_model("clock", use_signals=False, **args),
            "normalized": fit_model("normalized", use_signals=True, healthy=hm, **args)}


def predict(cfg, f: ReferenceModel, units: List[Unit], name: str) -> List[np.ndarray]:
    b = S.bench(cfg, name)
    return f.predict(units, b.baseline_cycles, b.half_life)


def fit_subset(cfg, name: str, seed: int) -> dict:
    """Fit on the training units, and the post-onset error of every training
    unit predicted by the models fitted without its fold (nested estimate)."""
    units = S.load_units(cfg, name)
    train, _ = S.split(cfg, name, units)
    models = fit_all(cfg, name, train)
    per_unit = {}
    for held in unit_folds(len(train), cfg.model.folds):
        inner = [u for i, u in enumerate(train) if i not in held]
        test_u = [train[i] for i in held]
        mods = fit_all(cfg, name, inner)
        for mname, f in mods.items():
            for u, p in zip(test_u, predict(cfg, f, test_u, name)):
                post = np.zeros(u.n_cycles, dtype=bool)
                if u.onset is not None:
                    post[u.onset:] = True
                per_unit.setdefault(u.unit, {})[mname] = post_mae(p, u.rul, post)
    summary = {"subset": name, "seed": seed,
               "methods": {k: {"cv_error": f.cv_error} for k, f in models.items()},
               "nested": {"per_unit": per_unit}}
    return {"models": models, "summary": summary}


def fit_path(cfg, name, seed) -> Path:
    return cfg.dir("results") / "reference" / f"{name}__seed{seed}.pkl"


def save_fit(cfg, name, seed, fit):
    p = fit_path(cfg, name, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(fit))
    (p.with_suffix(".json")).write_text(json.dumps(fit["summary"], indent=1, default=float))


def load_fit(cfg, name, seed) -> dict:
    return pickle.loads(fit_path(cfg, name, seed).read_bytes())
