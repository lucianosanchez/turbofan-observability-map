"""Null simulation of the external permutation test.

The external test of a fixed rule (``observability.permutation_test``) permutes
the group labels freely among the periods of each test unit. Its validity rests
on a symmetry of the labels (Theorem 3 of the article) that is doubtful when
the periods of a flight are ordered power bands. This module measures how often
the test rejects when both groups share the same slope.

For every subset the two-stage rules of the first seed are kept fixed, and the
test units keep their operating histories and the order of their periods. Every
signal is replaced by ``slope * D`` plus noise, with the same slope everywhere,
so every rejection is a false one. Two noise scenarios are simulated:

* ``independent``: standard normal noise, independent across periods;
* ``flight``: the residuals of the signal, detrended within every unit and
  stratum as in the real-noise experiments (R1), divided by their standard
  deviation and multiplied by a stationary Gaussian AR(1) factor with lag-one
  correlation ``rho`` across cycles. The factor is common to all the periods
  and signals of a cycle and independent across units, so the noise keeps the
  pattern of the residuals within a flight and becomes correlated across
  consecutive flights.

The statistic, the baselines and the free within-unit permutations are those of
the article; every replicate recomputes them. The same permutations of each pair
are reused in all replicates. Nothing here enters the hypotheses of the study.

    python -m opctx calfit  --config configs/study.yaml --subset DS04
    python -m opctx caltest --config configs/study.yaml   # results/calibration/REPORT.md
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from . import observability as ob
from . import obsstudy
from . import robstudy
from . import study

SCENARIOS = ("independent", "flight")


def cal_path(cfg, name):
    reps = cfg.calibration.replicates
    return cfg.dir("results") / "calibration" / f"{name}_{reps}.json"


def label_draws(groups, permutations, rng):
    """Row 0 is the observed labelling; the other rows are free within-unit permutations."""
    return [np.vstack([g] + [rng.permutation(g) for _ in range(permutations)]) for g in groups]


def stats(P, Gs, responses):
    """The statistic of ``observability._stats_from_labels`` for many responses at once.

    Within a unit and group, the numerator equals sum(D*y) minus the estimated
    baseline times sum(D). This linear form is computed for every label draw and
    every replicate, with the same fallback for groups with few early periods.
    Returns an array (label draws, replicates).
    """
    shape = (len(Gs[0]), responses[0].shape[1])
    sums = np.zeros(shape + (2, ))
    den = np.zeros((shape[0], 1, 2))
    uu = []
    for G, D, early, ys in zip(Gs, P.D, P.early, responses):
        num = np.empty_like(sums)
        mass = np.empty_like(den)
        base = early.astype(float) / early.sum() if early.sum() >= 2 else np.zeros(len(D))
        d = np.where(D > 0, D, 0)
        for k in (0, 1):
            mask = G == k
            w = (mask & early).astype(float)
            n = w.sum(axis=1, keepdims=True)
            w /= np.maximum(n, 1)
            w[n[:, 0] < 2] = base
            dx = mask * d
            mass[:, 0, k] = dx @ d
            num[:, :, k] = (dx - dx.sum(axis=1, keepdims=True) * w) @ ys
        sums += num
        den += mass
        uu.append((num, mass))
    slopes = sums / np.maximum(den, 1e-12)
    meat = np.zeros_like(sums)
    for num, mass in uu:
        meat += (num - slopes * mass)**2
    var = meat / np.maximum(den, 1e-12)**2
    T = (slopes[:, :, 1] - slopes[:, :, 0])**2 / np.maximum(var.sum(axis=2), 1e-12)
    T[(den[:, 0, :] <= 0).any(axis=1)] = 0
    return T


def noise_patterns(P, units, is_c):
    """Residuals detrended (intercept and slope on D) within every unit and stratum, as in R1."""
    residuals = []
    for u, y, d in zip(units, P.r, P.D):
        strata = robstudy._strata(u, is_c)
        e = np.zeros_like(y)
        for k in np.unique(strata):
            mask = strata == k
            X = np.column_stack([np.ones(mask.sum()), d[mask]])
            e[mask] = y[mask] - X @ np.linalg.lstsq(X, y[mask], rcond=None)[0]
        residuals.append(e)
    scale = np.vstack(residuals).std(axis=0)
    return [e / np.where(scale > 1e-12, scale, 1.) for e in residuals]


def run(cfg, name):
    """p-values of the external test for every testable pair of one subset and both scenarios."""
    C = cfg.calibration
    reps, seed = C.replicates, C.seed
    idx = robstudy.real_names(cfg).index(name)
    _, test = study.split(cfg, name, study.load_units(cfg, name))
    model = obsstudy.load_fit(cfg, name, cfg.seeds[0])["map"]
    P = model.prepare(test)
    eps = noise_patterns(P, test, study.is_cmapss(name))
    # One stationary AR(1) multiplier per cycle and unit, shared by all the
    # periods and signals of that cycle.
    wild = []
    for i, u in enumerate(test):
        rng = np.random.default_rng([seed, idx, i, 1])
        z = rng.normal(size=(u.n_cycles, reps))
        for t in range(1, len(z)):
            z[t] = C.rho * z[t - 1] + math.sqrt(1 - C.rho**2) * z[t]
        wild.append(z)
    result = {}
    for j, rule in enumerate(model.rules):
        if rule.tree is None:
            continue
        groups = model.groups(P, j)
        if all(np.unique(g).size < 2 for g in groups):
            continue
        signal = study.bench(cfg, name).signals[j]
        rng = np.random.default_rng([seed, idx, j, 2])
        iid = np.random.default_rng([seed, idx, j, 3])
        draws = label_draws(groups, cfg.observability.n_perm, rng)
        out = {k: [] for k in SCENARIOS}
        for lo in range(0, reps, 48):
            hi = min(reps, lo + 48)
            responses = []
            for u, e, d, z in zip(test, eps, P.D, wild):
                simple = iid.normal(size=(len(d), hi - lo))
                block = z[u.obs_cycle, lo:hi] * e[:, j, None]
                responses.append(C.slope * d[:, None] + np.hstack((simple, block)))
            T = stats(P, draws, responses)
            if lo == 0:
                # The batched statistic must match the code of the study.
                Q = ob.Prepared([y[:, :1] for y in responses], P.D, P.Z, P.early, P.cyc)
                check = ob._stats_from_labels(Q, 0, [g[:13] for g in draws])
                np.testing.assert_allclose(T[:len(check), 0], check, rtol=2e-7, atol=1e-9)
            if not np.all(np.isfinite(T)):
                raise ArithmeticError(f"non-finite statistic in {name} {signal}")
            ties = np.isclose(T[1:], T[0], rtol=1e-11, atol=1e-13)
            p = (1 + ((T[1:] >= T[0]) | ties).sum(axis=0)) / len(T)
            for k, v in zip(SCENARIOS, np.split(p, 2)):
                out[k].extend(v.tolist())
        result[signal] = out
    return result


def save(cfg, name, result):
    f = cal_path(cfg, name)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(result, indent=1))


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _wilson(k, n, z=1.959963985):
    rate = k / n
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    hw = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n**2)) / (1 + z * z / n)
    return max(0., center - hw), min(1., center + hw)


def _observed(cfg, name):
    """External p-values of the first seed for the subset (results/obs/test)."""
    f = obsstudy.obs_path(cfg, name, cfg.seeds[0], kind="test", ext="json")
    if not f.exists():
        return {}
    rows = json.loads(f.read_text())["validation"]
    return {r["signal"]: r.get("p") for r in rows}


def report(cfg):
    """results/calibration/REPORT.md and calibration.csv from the saved p-values."""
    C, o = cfg.calibration, cfg.observability
    reps = C.replicates
    names = robstudy.real_names(cfg)
    draws = {}
    for s in names:
        f = cal_path(cfg, s)
        if not f.exists():
            raise FileNotFoundError(f"{f}: run scripts/calibration.sh first")
        draws[s] = json.loads(f.read_text())
    keys = [(s, j) for s in names for j in draws[s]]
    n_all = sum(len(study.bench(cfg, s).signals) for s in names)
    dest = cfg.dir("results") / "calibration"
    L = ["# Null simulation of the external permutation test", "",
         f"The two-stage rules of seed {cfg.seeds[0]} are fixed and the test "
         f"units keep their order of periods. Every signal is replaced by {C.slope:g} * D plus noise, "
         f"with the same slope in both groups, so every rejection is false. {reps} simulated "
         f"test fleets per scenario, {len(keys)} testable pairs out of {n_all}, "
         f"{o.n_perm} free within-unit permutations per pair (reused in all replicates).", "",
         "- independent: standard normal noise.",
         f"- flight: residuals detrended within every unit and stratum (as in R1), multiplied by a "
         f"stationary Gaussian AR(1) factor (lag-one correlation {C.rho:g} across cycles) common to "
         "the periods and signals of a cycle.", "",
         "## All pairs", "",
         "| noise | rejected at alpha, among tests | rejected at alpha, over all pairs "
         "| replicates with some BH rejection | 95% Wilson interval |", "|---|---|---|---|---|"]
    detail, P, B = [], {}, {}
    for sc in SCENARIOS:
        p = np.array([draws[s][j][sc] for s, j in keys]).T
        if p.shape != (reps, len(keys)):
            raise ValueError("inconsistent number of replicates")
        raw = p < o.alpha
        bh = np.array([obsstudy._bh(row, o.q) for row in p])
        P[sc], B[sc] = p, bh
        k = int(bh.any(axis=1).sum())
        lo, hi = _wilson(k, reps)
        L.append(f"| {sc} | {raw.mean():.2%} | {raw.sum() / (reps * n_all):.2%} | "
                 f"{k}/{reps} ({k / reps:.2%}) | {lo:.2%} - {hi:.2%} |")
        for col, (s, j) in enumerate(keys):
            detail.append(dict(scenario=sc, subset=s, signal=j, replicates=reps,
                               rejected=int(raw[:, col].sum()), rate=float(raw[:, col].mean()),
                               rejected_BH=int(bh[:, col].sum())))
    L += ["", "Under the global null the false discovery rate of BH equals the probability of at "
          "least one rejection. The Wilson interval reflects simulation error only.", "",
          "## By benchmark", "",
          "BH is applied to the joint family of all testable pairs, as in the study.", "",
          "| noise | benchmark | pairs | rejected at alpha, among tests | range over pairs "
          "| replicates with some BH rejection in the benchmark |", "|---|---|---|---|---|---|"]
    for sc in SCENARIOS:
        for bank, test in (("C-MAPSS", study.is_cmapss), ("N-CMAPSS", lambda s: not study.is_cmapss(s))):
            cols = [i for i, (s, _) in enumerate(keys) if test(s)]
            if not cols:
                continue
            rates = (P[sc][:, cols] < o.alpha).mean(axis=0)
            k = int(B[sc][:, cols].any(axis=1).sum())
            L.append(f"| {sc} | {bank} | {len(cols)} | {(P[sc][:, cols] < o.alpha).mean():.2%} | "
                     f"{rates.min():.1%} - {rates.max():.1%} | {k}/{reps} ({k / reps:.1%}) |")
    L += ["", "## Observed p-values against the simulated null", "",
          "For every testable pair: the external p-value of the study (seed "
          f"{cfg.seeds[0]}), whether it passed BH, and the number of simulated null replicates "
          "with a p-value at most as large.", "",
          "| subset | signal | observed p | BH | independent | flight | rejected at alpha: independent "
          "| rejected at alpha: flight |", "|---|---|---|---|---|---|---|---|"]
    found = set()
    test_json = cfg.dir("results") / "obs" / "TEST.json"
    if test_json.exists():
        found = {tuple(x) for x in json.loads(test_json.read_text())["rules"]["rejected"]}
    for col, (s, j) in enumerate(keys):
        p_obs = _observed(cfg, s).get(j)
        if p_obs is None or not np.isfinite(p_obs):
            n_i = n_f = "--"
            shown = "--"
        else:
            n_i = int((P["independent"][:, col] <= p_obs + 1e-12).sum())
            n_f = int((P["flight"][:, col] <= p_obs + 1e-12).sum())
            shown = f"{p_obs:.3f}"
        L.append(f"| {s} | {j} | {shown} | {'*' if (s, j) in found else ''} | {n_i} | {n_f} | "
                 f"{(P['independent'][:, col] < o.alpha).mean():.3f} | "
                 f"{(P['flight'][:, col] < o.alpha).mean():.3f} |")
    L += ["", "This diagnostic is conditional on the fixed rules, the test histories and the two "
          "noise models. It does not recalibrate the p-values of the study, refit the screen in "
          "every replicate or establish control of the false discovery rate in general."]
    with (dest / "calibration.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(detail[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(detail)
    out = dest / "REPORT.md"
    out.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")
    return out
