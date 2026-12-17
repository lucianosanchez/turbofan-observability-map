"""Controlled experiments: real operating histories, synthetic gas-path signals.

The operating variables, cycles, remaining useful life and onset of
degradation of every unit (N-CMAPSS, or C-MAPSS FD002/FD004) are kept. The gas-path signals are replaced
by synthetic ones in which the sensitivity to degradation depends on the
operating point through a single parameter beta:

    x_ij = f_j(o_i) + a_uj + c_j * s_beta(o_i) * D_u(t_i) + e_ij,

* f_j: a smooth effect of the operating point (quadratic in the standardized
  operating variables), much larger than the drift, so that mixing operating
  points masks it unless it is removed;
* a_uj: a unit offset (manufacturing scatter);
* D_u(t) = max(0, t - onset_u) / (T_u - onset_u): degradation, 0 before the
  onset and 1 at failure;
* s_beta(o) = exp(beta * v_std(o)) / mean: sensitivity, uniform for beta = 0
  and increasingly concentrated at high values of one operating variable v as
  beta grows (throttle, TRA, on N-CMAPSS histories; altitude, op1, on C-MAPSS
  histories), normalized to mean one over the observations of the subset;
* c_j: amplitude of channel j, so that the pooled end-of-life drift of one
  observation is ``snr_end`` noise units on average (the drift estimated by
  smoothing many observations has a much higher signal-to-noise ratio);
* e_ij: unit-variance Gaussian noise.

The region where the signals are more sensitive is therefore known, which
gives the true answer against which the rules of the observability map are
checked: no difference between regions for beta = 0, and a higher sensitivity
at high values of v for beta > 0.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .observations import Unit


def parse(name: str):
    """'DS03~b2~s0.5' -> ('DS03', 2.0, 0.5)."""
    base, rest = name.split("~b")
    b, snr = rest.split("~s")
    return base, float(b), float(snr)


def is_controlled(name: str) -> bool:
    return "~b" in name


def synthesize(units: List[Unit], op_vars: List[str], beta: float, snr_end: float,
               n_channels: int, seed: int, sens_var: str = "TRA") -> List[Unit]:
    from dataclasses import replace
    rng = np.random.default_rng(seed)
    O = np.vstack([u.op for u in units])
    mu, sd = O.mean(0), np.where(O.std(0) > 1e-12, O.std(0), 1.0)
    tra = op_vars.index(sens_var)
    p_o = O.shape[1]
    # operating effect: quadratic, several times larger than the drift
    lin = rng.normal(0, 3.0, size=(p_o, n_channels))
    quad = rng.normal(0, 1.5, size=(p_o, n_channels))
    s_all = np.exp(beta * (O[:, tra] - mu[tra]) / sd[tra])
    s_norm = s_all.mean()
    amp = snr_end * rng.uniform(0.5, 1.5, size=n_channels)
    amp *= snr_end / amp.mean()
    out = []
    for u in units:
        o = (u.op - mu) / sd
        f = o @ lin + (o ** 2) @ quad
        a = rng.normal(0, 1.0, size=n_channels)
        T, on = u.n_cycles, (u.onset if u.onset is not None else u.n_cycles)
        D = np.clip(u.obs_cycle - on, 0, None) / max(T - on, 1)
        s = np.exp(beta * o[:, tra]) / s_norm
        x = f + a + (s * D)[:, None] * amp[None, :] + rng.normal(0, 1.0, size=(len(D), n_channels))
        out.append(replace(u, sig=x))
    return out
