"""Study of the observability map: development (training units only) and test.

Development (``obsfit``): for every subset and seed, the map is fitted on the
training units, and a cross-validation by units gives the cross-fitted
permutation test of every signal's rule, each held-out unit grouped by the rule
learned without it.

Test (``obseval``): the rules fitted on all the training units are validated on
the test units with the same permutation test. The acceptance criteria
(configs/study.yaml, ``observability``) are applied by ``obstest``.
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import residuals as RES
from . import observability as OB
from . import study as S
from .data import controlled


def signal_names(cfg, name):
    if controlled.is_controlled(name):
        return [f"c{j + 1}" for j in range(cfg.controlled.n_channels)]
    return list(S.bench(cfg, name).signals)


def is_real(name):
    return not controlled.is_controlled(name)


def fit_map(cfg, name, units):
    b, m, o = S.bench(cfg, name), cfg.model, cfg.observability
    hm = RES.healthy_model(units, m.healthy_cycles)
    return OB.fit_map(units, hm, m.healthy_cycles, b.baseline_cycles, K=2, depth=o.depth,
                      d_min=o.d_min, seed=0, gate_alpha=o.gate_alpha, gate_folds=m.folds,
                      gate_perm=o.gate_perm)


def _rule_summary(cfg, name, M, P):
    b = S.bench(cfg, controlled.parse(name)[0] if controlled.is_controlled(name) else name)
    sn = signal_names(cfg, name)
    out = []
    for j, rule in enumerate(M.rules):
        out.append({"signal": sn[j], "has_rule": rule.tree is not None,
                    "gate_p": None if M.gate is None else M.gate[j],
                    "s": rule.s.tolist(), "freq": rule.freq.tolist(),
                    "latent_s": rule.latent_s.tolist(), "agreement": rule.agreement,
                    "text": OB.rule_lines(M, j, b.op_vars, sn[j]),
                    "contrastive": OB.contrastive(M, P, j)})
    return out


def obs_fit(cfg, name, seed) -> dict:
    units = S.load_units(cfg, name)
    train, _ = S.split(cfg, name, units)
    M, P = fit_map(cfg, name, train)
    summary = {"subset": name, "seed": seed, "rules": _rule_summary(cfg, name, M, P)}
    # cross-validation by units
    o = cfg.observability
    folds = RES.unit_folds(len(train), cfg.model.folds)
    crossP = OB.Prepared([], [], [], [])
    crossG = [[] for _ in M.rules]
    for held in folds:
        inner = [u for i, u in enumerate(train) if i not in set(held)]
        hu = [train[i] for i in held]
        M_in, _ = fit_map(cfg, name, inner)
        Ph = M_in.prepare(hu)
        crossP.r += Ph.r; crossP.D += Ph.D; crossP.Z += Ph.Z; crossP.early += Ph.early
        for j in range(len(M.rules)):
            crossG[j] += M_in.groups(Ph, j)
    rng = np.random.default_rng(seed)
    cross = []
    for j in range(len(M.rules)):
        g = crossG[j]
        if all(len(np.unique(x)) < 2 for x in g):
            cross.append({"j": j, "p": float("nan"), "T": float("nan"), "explained": 0.0})
            continue
        t = OB.permutation_test(crossP, j, g, 2, o.n_perm, rng)
        t["explained"] = OB.explained_fraction(crossP, j, g, 2)
        t["j"] = j
        cross.append(t)
    summary["crossfit"] = cross
    return {"map": M, "summary": summary}


def obs_path(cfg, name, seed, kind="fits", ext="pkl") -> Path:
    d = cfg.dir("results") / "obs" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}__seed{seed}.{ext}"


def save_fit(cfg, name, seed, fit):
    with open(obs_path(cfg, name, seed), "wb") as fh:
        pickle.dump(fit, fh)
    obs_path(cfg, name, seed, ext="json").write_text(
        json.dumps(fit["summary"], indent=1, default=float))


def load_fit(cfg, name, seed):
    with open(obs_path(cfg, name, seed), "rb") as fh:
        return pickle.load(fh)


def obs_evaluate(cfg, name, seed, fit) -> dict:
    units = S.load_units(cfg, name)
    train, test = S.split(cfg, name, units)
    o = cfg.observability
    M = fit["map"]
    val = OB.validate_map(M, test, o.n_perm, seed=1000 + seed)
    sn = signal_names(cfg, name)
    for v in val:
        v["signal"] = sn[v["j"]]
    out_extra = {}
    if controlled.is_controlled(name):
        # calibration (E1): the rules before the internal validation, which
        # removes most of them when the sensitivity is uniform
        b, m = S.bench(cfg, name), cfg.model
        hm = RES.healthy_model(train, m.healthy_cycles)
        M_raw, _ = OB.fit_map(train, hm, m.healthy_cycles, b.baseline_cycles, K=2,
                              depth=o.depth, d_min=o.d_min, seed=0, gate_alpha=None)
        raw = OB.validate_map(M_raw, test, o.n_perm, seed=2000 + seed)
        for v in raw:
            v["signal"] = sn[v["j"]]
        out_extra["validation_raw"] = raw
    return {"subset": name, "seed": seed, "validation": val, **out_extra}


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def _bh(pvals, q):
    """Benjamini-Hochberg: boolean mask of rejected hypotheses."""
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    rej = np.zeros(p.size, dtype=bool)
    if not ok.any():
        return rej
    idx = np.flatnonzero(ok)
    ps = p[idx]; order = np.argsort(ps); m = ps.size
    thr = q * (np.arange(1, m + 1) / m)
    passed = ps[order] <= thr
    if passed.any():
        k = np.max(np.flatnonzero(passed))
        rej[idx[order[:k + 1]]] = True
    return rej


def gain(s, q):
    """Gain of weighting over averaging, sum(q s^2) / (sum(q s))^2, from the
    group sensitivities s and the shares q of periods (equal noise variances)."""
    if not s or not q or len(s) < 2:
        return None
    s, q = np.asarray(s, float), np.asarray(q, float)
    mu = float(q @ s)
    return float(q @ s ** 2) / mu ** 2 if abs(mu) > 1e-12 else float("inf")


def _cp_upper(k, n, conf=0.95):
    from scipy.stats import beta
    return 1.0 if k == n else float(beta.ppf(conf, k + 1, n - k))


def _cp_lower(k, n, conf=0.95):
    from scipy.stats import beta
    return 0.0 if k == 0 else float(beta.ppf(1 - conf, k, n - k + 1))


def _load(cfg, kind):
    d = cfg.dir("results") / "obs" / kind
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]


def _bank_of(name):
    base = controlled.parse(name)[0] if controlled.is_controlled(name) else name
    return "C-MAPSS" if S.is_cmapss(base) else "N-CMAPSS"


def _fmt(x, d=2):
    return "--" if x is None or not np.isfinite(x) else f"{x:.{d}f}"


def dev_report(cfg) -> Path:
    recs = [r for r in _load(cfg, "fits") if r["seed"] == cfg.seeds[0]]
    L = ["# Observability map: development report (training units only)", "",
         "Cross-fitted permutation test: every held-out unit is grouped by the rule learned "
         "without it; labels permuted among the periods of each unit.", ""]
    a = cfg.observability.alpha
    # calibration and power in the controlled experiments
    L += ["## Controlled experiments: rejection rate at alpha = %g" % a, "",
          "| bank | c | beta | rejected / tests | rate | 90% CP interval |", "|---|---|---|---|---|---|"]
    ctrl = defaultdict(list)
    for r in recs:
        if controlled.is_controlled(r["subset"]):
            base, beta, snr = controlled.parse(r["subset"])
            for t in r["crossfit"]:
                ctrl[(_bank_of(r["subset"]), snr, beta)].append(t["p"])
    for k in sorted(ctrl):
        ps = np.array(ctrl[k], float); ps = ps[np.isfinite(ps)]
        n = ps.size; rj = int((ps < a).sum())
        L.append(f"| {k[0]} | {k[1]:g} | {k[2]:g} | {rj}/{n} | {_fmt(rj / max(n, 1))} | "
                 f"[{_fmt(_cp_lower(rj, n))}, {_fmt(_cp_upper(rj, n))}] |")
    # real benchmarks
    real = [r for r in recs if is_real(r["subset"])]
    pairs = [(r["subset"], r["rules"][t["j"]]["signal"], t["p"], t.get("explained", 0.0))
             for r in real for t in r["crossfit"]]
    rej = _bh([p for _, _, p, _ in pairs], cfg.observability.q)
    L += ["", "## Public benchmarks: cross-fitted test per signal (BH q = %g over finite p-values)" %
          cfg.observability.q, "", "| subset | signal | p | explained | BH |", "|---|---|---|---|---|"]
    for (s, sg, p, ex), rr in zip(pairs, rej):
        L.append(f"| {s} | {sg} | {_fmt(p, 3)} | {_fmt(ex)} | {'*' if rr else ''} |")
    L += ["", f"Pairs rejected after BH: {int(rej.sum())} of {len(pairs)}", "",
          "## Rules (all training units)", ""]
    for r in real:
        L.append(f"### {r['subset']}")
        for rule in r["rules"]:
            L += ["    " + x for x in rule["text"]]
        L.append("")
    p = cfg.dir("results") / "obs" / "DEVELOPMENT.md"
    p.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")
    return p


def test_report(cfg) -> Path:
    recs = _load(cfg, "test")
    o = cfg.observability
    a = o.alpha
    out = {}
    L = ["# Observability map: test report", "",
         "Criteria fixed from the development report (configs/study.yaml, observability).", ""]
    seed0 = [r for r in recs if r["seed"] == cfg.seeds[0]]
    # E1: calibration with uniform sensitivity, on the rules before the internal
    # validation; E2: power with concentrated sensitivity, on the validated rules
    # (a signal whose rule was removed by the internal validation counts as a
    # non-rejection).
    def rate(beta, snr, key, only_rules):
        ps = []
        for r in seed0:
            if not controlled.is_controlled(r["subset"]):
                continue
            _, b_, c_ = controlled.parse(r["subset"])
            if b_ != beta or c_ != snr:
                continue
            for t in r.get(key, []):
                if t.get("rule"):
                    ps.append(t["p"])
                elif not only_rules:
                    ps.append(1.0)
        ps = np.array(ps, float); ps = ps[np.isfinite(ps)]
        return int((ps < a).sum()), int(ps.size)
    e1 = {}
    for snr in cfg.controlled.snr_end:
        k, n = rate(0.0, snr, "validation_raw", True)
        e1[f"c={snr:g}"] = {"rejected": k, "n": n, "rate": k / max(n, 1),
                            "cp_lower": _cp_lower(k, n), "cp_upper": _cp_upper(k, n)}
    k = sum(v["rejected"] for v in e1.values()); n = sum(v["n"] for v in e1.values())
    e1_pass = n > 0 and _cp_lower(k, n) <= a
    out["E1"] = {"by_c": e1, "pooled": [k, n], "pass": bool(e1_pass)}
    k3, n3 = rate(3.0, o.snr, "validation", False)
    e2_pass = n3 > 0 and k3 / n3 >= o.power_min
    out["E2"] = {"rejected": k3, "n": n3, "rate": k3 / max(n3, 1), "pass": bool(e2_pass)}
    L += ["## E1: calibration (beta = 0, rules before the internal validation, all channels and subsets)", ""]
    for c, v in e1.items():
        L.append(f"- {c}: {v['rejected']}/{v['n']} rejected ({_fmt(v['rate'])}), "
                 f"90% CP [{_fmt(v['cp_lower'])}, {_fmt(v['cp_upper'])}]")
    L += [f"- pooled: {k}/{n}; lower CP bound {_fmt(_cp_lower(k, n))} <= alpha: **{e1_pass}**", "",
          f"## E2: power (beta = 3, c = {o.snr:g}; validated rules, channels without a rule count as non-rejections)", "",
          f"- {k3}/{n3} rejected ({_fmt(k3 / max(n3, 1))}) >= {o.power_min}: **{e2_pass}**", ""]
    # Rules on the test units: Benjamini-Hochberg over finite p-values
    real = [r for r in seed0 if is_real(r["subset"])]
    pairs = [(r["subset"], t["signal"], t.get("p", np.nan), t.get("explained", np.nan),
              t.get("s_train"), t.get("s"), gain(t.get("s"), t.get("freq_eval")))
             for r in real for t in r["validation"]]
    rej = _bh([p[2] for p in pairs], o.q)
    hit = [(s, sg) for (s, sg, *_), rr in zip(pairs, rej) if rr]
    out["rules"] = {"rejected": hit}
    L += ["## Rules on the test units of the public benchmarks (BH q = %g)" % o.q, "",
          "| subset | signal | p | explained | s train | s test | G | BH |",
          "|---|---|---|---|---|---|---|---|"]
    for (s, sg, p, ex, st, se, g), rr in zip(pairs, rej):
        fs = lambda v: "--" if not v else "/".join(f"{x:+.2f}" for x in v)
        L.append(f"| {s} | {sg} | {_fmt(p, 4)} | {_fmt(ex)} | {fs(st)} | {fs(se)} | {_fmt(g)} | "
                 f"{'*' if rr else ''} |")
    tested = sum(bool(np.isfinite(row[2])) for row in pairs)
    L += ["", f"Pairs passing BH: {len(hit)} of {tested} tested ({len(pairs)} candidate pairs)", ""]
    d = cfg.dir("results") / "obs"
    (d / "TEST.json").write_text(json.dumps(out, indent=1, default=float))
    p = d / "TEST.md"
    p.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")
    return p
