"""Maintenance decision cost / risk model.

Turns a per-cycle RUL prediction into a condition-based-maintenance decision and
scores it with a safety-driven, asymmetric cost. This connects the prognostic
output to the quantity that matters for safety: the expected cost of acting on
the prediction, and the rate of in-service failures.

Decision rule. With a maintenance lead time ``lead`` (cycles needed to schedule
and perform the action), an alarm is raised at the first cycle whose predicted
RUL drops to an alarm threshold ``theta`` or below. Acting at that cycle is
feasible only if the *true* remaining life there is still at least ``lead``;
otherwise the component fails in service before maintenance can be completed.
The threshold ``theta`` is not fixed a priori: it is calibrated per method on
the training fleet to minimize expected cost, so each method is evaluated at its
own cost-optimal operating point and biases in the predicted RUL near
end-of-life do not unfairly penalize one method over another.

Cost model (per unit).
* In-service failure (no alarm in time, or alarm too late): cost ``c_f`` --- the
  large, safety-critical corrective cost.
* Preventive replacement: cost ``c_p`` plus ``c_e`` per cycle of serviceable
  life wasted beyond what the lead time requires, ``excess = rul_true(alarm) -
  lead``. This penalizes premature alarms (the false-positive side).

A model that detects late incurs failures; one that detects prematurely wastes
life; the asymmetry ``c_f >> c_p`` reflects that, in aviation, a failure is far
costlier than an early replacement.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def unit_cost(rul_pred: np.ndarray, rul_true: np.ndarray, theta: float,
              lead: float, c_f: float, c_p: float, c_e: float
              ) -> Tuple[float, bool, float]:
    """Return (cost, failed, wasted_excess) for one unit at alarm threshold ``theta``."""
    T = int(min(len(rul_pred), len(rul_true)))
    alarm = None
    for t in range(T):
        v = rul_pred[t]
        if np.isfinite(v) and v <= theta:
            alarm = t
            break
    if alarm is None or rul_true[alarm] < lead:
        return float(c_f), True, 0.0
    excess = float(max(0.0, rul_true[alarm] - lead))
    return float(c_p + c_e * excess), False, excess


def fleet_cost(rul_preds: Sequence[np.ndarray], rul_trues: Sequence[np.ndarray],
               theta: float, lead: float, c_f: float, c_p: float, c_e: float) -> dict:
    """Aggregate the decision cost over a fleet at a fixed alarm threshold."""
    costs, fails, waste = [], [], []
    for rp, rt in zip(rul_preds, rul_trues):
        c, f, w = unit_cost(np.asarray(rp, float), np.asarray(rt, float),
                            theta, lead, c_f, c_p, c_e)
        costs.append(c); fails.append(f); waste.append(w)
    if not costs:
        return dict(exp_cost=float("nan"), fail_rate=float("nan"),
                    mean_waste=float("nan"), n=0)
    return dict(exp_cost=float(np.mean(costs)),
                fail_rate=float(np.mean(fails)),
                mean_waste=float(np.mean(waste)), n=len(costs))


def _theta_grid(train_preds: Sequence[np.ndarray], lead: float) -> np.ndarray:
    hi = 0.0
    for rp in train_preds:
        rp = np.asarray(rp, float)
        rp = rp[np.isfinite(rp)]
        if rp.size:
            hi = max(hi, float(np.percentile(rp, 95)))
    hi = max(hi, lead + 1.0)
    return np.unique(np.concatenate([[lead], np.linspace(lead, hi, 40)]))


def calibrate_theta(train_preds, train_trues, lead, c_f, c_p, c_e) -> float:
    """Pick the alarm threshold that minimizes expected cost on the training fleet."""
    best_theta, best = lead, float("inf")
    for theta in _theta_grid(train_preds, lead):
        m = fleet_cost(train_preds, train_trues, theta, lead, c_f, c_p, c_e)
        if m["exp_cost"] < best - 1e-12:
            best, best_theta = m["exp_cost"], float(theta)
    return best_theta


def eval_method(train_preds, train_trues, test_preds, test_trues,
                lead: float, c_f: float, c_p: float, c_e: float) -> dict:
    """Calibrate the alarm threshold on train, evaluate the decision cost on test."""
    theta = calibrate_theta(train_preds, train_trues, lead, c_f, c_p, c_e)
    m = fleet_cost(test_preds, test_trues, theta, lead, c_f, c_p, c_e)
    m["theta"] = theta
    return m
