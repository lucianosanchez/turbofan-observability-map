"""Prognostic models fed by the observability map, and black-box references.

* ``ObsLinear``: the readable model. Ridge head on [1, t/100, drift_j, D_hat_j],
  drift_j the ordinary exponentially weighted drift of signal j and D_hat_j the
  observability-weighted drift of the signals whose rule passed validation
  (each period weighted by s_g / sigma_g^2 of its group).
* ``BlackBox``: gradient-boosted trees or an average of five multilayer
  perceptrons on causal
  features of each cycle: t/100, the exponentially weighted drift of every
  scaled residual (all periods, as the normalized model), and the exponentially
  weighted mean of the standardized operating variables. With ``use_obs`` the
  D_hat_j of the map are added to the inputs (the observability layer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.signal import lfilter

from . import residuals as RES
from . import observability as OB


def _post(u):
    post = np.zeros(u.n_cycles, dtype=bool)
    if u.onset is not None:
        post[u.onset:] = True
    return post


def base_features(units, M: OB.ObservabilityMap, rho):
    """[t/100, pooled EW drift of each scaled residual, EW mean of the context]."""
    P = M.prepare(units, with_D=False)
    X = []
    for u, r, Z in zip(units, P.r, P.Z):
        F, _, _ = RES.drift(u, r, np.ones(len(r)), M.baseline_cycles, rho)
        T = u.n_cycles
        num = np.zeros((T, Z.shape[1])); den = np.zeros(T)
        np.add.at(num, u.obs_cycle, Z); np.add.at(den, u.obs_cycle, 1.0)
        N = lfilter([1.0], [1.0, -rho], num, axis=0); W = lfilter([1.0], [1.0, -rho], den)
        C = np.where(W[:, None] > 1e-9, N / np.maximum(W[:, None], 1e-9), 0.0)
        X.append(np.column_stack([np.arange(T) / 100.0, F, C]))
    return X, P


def obs_features(units, M, rho, P=None):
    return OB.weighted_drift(M, units, rho, P)


@dataclass
class ObsLinear:
    M: OB.ObservabilityMap
    half_life: float
    lam: float
    w: np.ndarray = None
    mean: np.ndarray = None
    scale: np.ndarray = None
    oof: list = field(default_factory=list)

    def design(self, units):
        """[1, t/100, ordinary drift of every signal, observability-weighted
        drift of the signals whose rule passed validation]."""
        rho = 0.5 ** (1.0 / self.half_life)
        P = self.M.prepare(units, with_D=False)
        Dh = obs_features(units, self.M, rho, P)
        keep = [j for j, r in enumerate(self.M.rules) if r.tree is not None]
        X = []
        for u, r, d in zip(units, P.r, Dh):
            F, _, _ = RES.drift(u, r, np.ones(len(r)), self.M.baseline_cycles, rho)
            X.append(np.column_stack([np.ones(u.n_cycles), np.arange(u.n_cycles) / 100.0, F,
                                      d[:, keep]]))
        return X

    def fit(self, units):
        X = self.design(units)
        self.w, self.mean, self.scale = RES.fit_head(X, [u.rul.astype(float) for u in units], self.lam)
        return self

    def predict(self, units, baseline_cycles=None, half_life=None):
        return RES.predict_head(self.design(units), self.w, self.mean, self.scale)


@dataclass
class BlackBox:
    M: OB.ObservabilityMap
    kind: str                      # "gbm" | "mlp"
    use_obs: bool
    half_life: float
    seed: int = 0
    model: object = None
    xm: np.ndarray = None
    xs: np.ndarray = None
    oof: list = field(default_factory=list)

    def features(self, units):
        rho = 0.5 ** (1.0 / self.half_life)
        X, P = base_features(units, self.M, rho)
        if self.use_obs:
            Dh = obs_features(units, self.M, rho, P)
            keep = [j for j, r in enumerate(self.M.rules) if r.tree is not None]
            X = [np.column_stack([x, d[:, keep]]) for x, d in zip(X, Dh)]
        return X

    def _make(self):
        if self.kind == "gbm":
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                 min_samples_leaf=20, random_state=self.seed)
        from sklearn.neural_network import MLPRegressor
        from sklearn.ensemble import VotingRegressor
        # average of five networks with different initializations (variance reduction)
        nets = [(f"n{k}", MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                        learning_rate_init=1e-3, max_iter=1000,
                                        early_stopping=True, n_iter_no_change=20,
                                        random_state=100 * self.seed + k)) for k in range(5)]
        return VotingRegressor(nets)

    def fit(self, units):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        X = np.vstack(self.features(units)); y = np.concatenate([u.rul for u in units]).astype(float)
        self.xm, self.xs = X.mean(0), np.where(X.std(0) > 1e-12, X.std(0), 1.0)
        self.model = self._make().fit((X - self.xm) / self.xs, y)
        return self

    def predict(self, units, baseline_cycles=None, half_life=None):
        out = []
        for x in self.features(units):
            out.append(np.clip(self.model.predict((x - self.xm) / self.xs), 0.0, None))
        return out


def add_oof(model_factory, units, folds):
    """Out-of-fold predictions on the training units (alarm calibration)."""
    oof = [None] * len(units)
    for held in folds:
        tr = [u for i, u in enumerate(units) if i not in set(held)]
        m = model_factory(tr)
        for i, p in zip(held, m.predict([units[i] for i in held])):
            oof[i] = p
    return oof


# ---------------------------------------------------------------------------
# One-dimensional convolutional network on windows of cycles (needs PyTorch)
# ---------------------------------------------------------------------------

@dataclass
class ConvNet:
    """Average of ``n_ens`` one-dimensional convolutional networks, with different
    initializations, on windows of the last W cycles of the causal per-cycle
    features of BlackBox (t/100, ordinary drift of every signal, exponentially
    weighted context; with ``use_obs``, also the observability-weighted drift).
    Each network: two convolutional layers (32 filters, width 5), a dense layer
    of 64 units and a linear output, trained with Adam on the squared error of
    RUL/100. Averaging reduces the large run-to-run variability of a single
    network trained on few units."""
    M: OB.ObservabilityMap
    use_obs: bool
    half_life: float
    seed: int = 0
    window: int = 30
    epochs: int = 60
    n_ens: int = 5
    nets: list = field(default_factory=list)
    xm: np.ndarray = None
    xs: np.ndarray = None
    oof: list = field(default_factory=list)

    def features(self, units):
        return BlackBox(self.M, "cnn", self.use_obs, self.half_life, self.seed).features(units)

    def _windows(self, X):
        W = self.window
        pad = np.repeat(X[:1], W - 1, axis=0)
        Xp = np.vstack([pad, X])
        idx = np.arange(len(X))[:, None] + np.arange(W)[None, :]
        return Xp[idx].transpose(0, 2, 1)            # (T, C, W)

    def _build(self, c_in):
        import torch.nn as nn
        W = self.window
        return nn.Sequential(nn.Conv1d(c_in, 32, 5), nn.ReLU(), nn.Conv1d(32, 32, 5), nn.ReLU(),
                             nn.Flatten(), nn.Linear(32 * (W - 8), 64), nn.ReLU(), nn.Linear(64, 1))

    def fit(self, units):
        import torch
        torch.set_num_threads(1)
        F = self.features(units)
        allX = np.vstack(F)
        self.xm, self.xs = allX.mean(0), np.where(allX.std(0) > 1e-12, allX.std(0), 1.0)
        X = np.concatenate([self._windows((f - self.xm) / self.xs) for f in F]).astype(np.float32)
        y = (np.concatenate([u.rul for u in units]) / 100.0).astype(np.float32)
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
        n = len(Xt)
        self.nets = []
        for k in range(self.n_ens):
            torch.manual_seed(1000 * (self.seed + 1) + k)
            net = self._build(X.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
            g = torch.Generator().manual_seed(2000 * (self.seed + 1) + k)
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=g)
                for b in range(0, n, 256):
                    idx = perm[b:b + 256]
                    opt.zero_grad()
                    loss = ((net(Xt[idx]).squeeze(1) - yt[idx]) ** 2).mean()
                    loss.backward()
                    opt.step()
            self.nets.append(net)
        return self

    def predict(self, units, baseline_cycles=None, half_life=None):
        import torch
        out = []
        with torch.no_grad():
            for f in self.features(units):
                X = torch.from_numpy(self._windows((f - self.xm) / self.xs).astype(np.float32))
                p = np.mean([net(X).squeeze(1).numpy() for net in self.nets], axis=0)
                out.append(np.clip(p * 100.0, 0.0, None))
        return out
