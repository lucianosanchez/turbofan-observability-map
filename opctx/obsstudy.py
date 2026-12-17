"""Study of the observability map: development (training units only) and test.

Development (``obsfit``): for every subset and seed, the map and the prognostic
models are fitted on the training units; a nested cross-validation by units
gives (i) the cross-fitted permutation test of every signal's rule, each
held-out unit grouped by the rule learned without it, and (ii) the nested
post-onset error of every prognostic model.

Test (``obseval``): the rules fitted on all the training units are validated on
the test units with the same permutation test, and the prognostic models are
applied to the test units. The acceptance criteria (configs/study.yaml,
``observability``) are applied by ``obstest``.
"""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import reference as REF
from . import residuals as RES
from . import maintenance as MNT
from . import observability as OB
from . import prognosis as PR
from . import study as S
from .data import controlled

OBS_METHODS = ["observable", "gbm", "gbm_obs", "mlp", "mlp_obs"]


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


def make_model(cfg, name, method, M, seed):
    b = S.bench(cfg, name)
    if method == "observable":
        return PR.ObsLinear(M, b.half_life, cfg.model.lam)
    kind, use_obs = method.split("_")[0], method.endswith("_obs")
    return PR.BlackBox(M, kind, use_obs, b.half_life, seed)


def methods_for(name):
    return OBS_METHODS if is_real(name) else ["observable"]


def fit_models(cfg, name, train, seed, with_oof=True):
    M, P = fit_map(cfg, name, train)
    models = {}
    folds = RES.unit_folds(len(train), cfg.model.folds)
    fold_maps = [fit_map(cfg, name, [u for i, u in enumerate(train) if i not in set(h)])[0]
                 for h in folds] if with_oof else None
    for meth in methods_for(name):
        mod = make_model(cfg, name, meth, M, seed).fit(train)
        if with_oof:
            oof = [None] * len(train)
            for held, Mf in zip(folds, fold_maps):
                tr = [u for i, u in enumerate(train) if i not in set(held)]
                f = make_model(cfg, name, meth, Mf, seed).fit(tr)
                for i, pr in zip(held, f.predict([train[i] for i in held])):
                    oof[i] = pr
            mod.oof = oof
        models[meth] = mod
    return M, P, models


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
    M, P, models = fit_models(cfg, name, train, seed, with_oof=True)
    summary = {"subset": name, "seed": seed, "rules": _rule_summary(cfg, name, M, P)}
    # nested cross-validation by units
    o = cfg.observability
    folds = RES.unit_folds(len(train), cfg.model.folds)
    per_unit = defaultdict(dict)
    crossP = OB.Prepared([], [], [], [])
    crossG = [[] for _ in M.rules]
    for held in folds:
        inner = [u for i, u in enumerate(train) if i not in set(held)]
        hu = [train[i] for i in held]
        M_in, _, mods = fit_models(cfg, name, inner, seed, with_oof=False)
        Ph = M_in.prepare(hu)
        crossP.r += Ph.r; crossP.D += Ph.D; crossP.Z += Ph.Z; crossP.early += Ph.early
        for j in range(len(M.rules)):
            crossG[j] += M_in.groups(Ph, j)
        for meth, f in mods.items():
            for u, p in zip(hu, f.predict(hu)):
                per_unit[u.unit][meth] = RES.post_mae(p, u.rul, PR._post(u))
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
    summary["nested"] = {"per_unit": per_unit}
    return {"map": M, "models": models, "summary": summary}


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
    dc = cfg.decision
    args = (dc.lead, dc.c_f, dc.c_p, dc.c_e)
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
    # prognostic models, with the reference models (results/reference)
    models = dict(fit["models"])
    old = REF.load_fit(cfg, name, seed)["models"]
    for ref in ("clock", "normalized"):
        models[ref] = old[ref]
    records = {u.unit: {"unit": u.unit} for u in test}
    for mname, f in models.items():
        if mname in ("clock", "normalized"):
            preds = REF.predict(cfg, f, test, name)
        else:
            preds = f.predict(test)
        theta = MNT.calibrate_theta(f.oof, [u.rul for u in train], *args)
        for u, p in zip(test, preds):
            cost, fail, waste = MNT.unit_cost(p, u.rul, theta, *args)
            records[u.unit][mname] = {"post_mae": RES.post_mae(p, u.rul, PR._post(u)),
                                      "fail": float(fail), "waste": waste, "cost": cost}
    return {"subset": name, "seed": seed, "validation": val, "units": list(records.values()),
            **out_extra}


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


def bootstrap_contrast(data, subsets, a, b, metric, n_boot, rng):
    """Mean over subsets of the unit mean of metric(a) - metric(b), with a 95% interval."""
    def subset_mean(s, units):
        vals = [r[a][metric] - r[b][metric] for u in units for r in data[s][u]
                if a in r and b in r and np.isfinite(r[a][metric]) and np.isfinite(r[b][metric])]
        return np.mean(vals) if vals else np.nan
    point = np.nanmean([subset_mean(s, list(data[s])) for s in subsets])
    boots = []
    for _ in range(n_boot):
        vals = []
        for s in subsets:
            ids = list(data[s])
            draw = [ids[i] for i in rng.integers(0, len(ids), len(ids))]
            vals.append(subset_mean(s, draw))
        boots.append(np.nanmean(vals))
    return float(point), [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]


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
          "| bank | c | beta | rejected / tests | rate | 95% CP interval |", "|---|---|---|---|---|---|"]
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
    L += ["", "## Public benchmarks: cross-fitted test per signal (BH q = %g over all pairs)" %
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
    # prognosis
    old = {}
    for p in sorted((cfg.dir("results") / "reference").glob("*.json")):
        s = json.loads(p.read_text())
        if s["seed"] == cfg.seeds[0]:
            old[s["subset"]] = s["nested"]["per_unit"]
    L += ["## Prognosis, nested CV (post-onset MAE, unweighted mean over subsets)", ""]
    allrecs = [r for r in _load(cfg, "fits") if is_real(r["subset"])]
    for bank, subs in (("C-MAPSS FD002+FD004", ["FD002", "FD004"]),
                       ("C-MAPSS FD001+FD003", ["FD001", "FD003"]),
                       ("N-CMAPSS", list(cfg.ncmapss.subsets))):
        vals = defaultdict(list)
        for s in subs:
            per = defaultdict(list)
            for r in allrecs:
                if r["subset"] != s:
                    continue
                for uid, d in r["nested"]["per_unit"].items():
                    for m, v in d.items():
                        per[m].append(v)
                    if s in old and str(uid) in old[s]:
                        per["normalized"].append(old[s][str(uid)]["normalized"])
            for m, v in per.items():
                vals[m].append(np.nanmean(v))
        L.append(f"- {bank}: " + ", ".join(f"{m} {_fmt(np.mean(v))}" for m, v in sorted(vals.items())))
    # controlled prognosis
    L += ["", "## Controlled: observable vs normalized (nested, by beta)", ""]
    for c in cfg.controlled.snr_end:
        for bank, bases in (("C-MAPSS", ["FD002", "FD004"]), ("N-CMAPSS", list(cfg.ncmapss.subsets))):
            row = []
            for beta in cfg.controlled.betas:
                d = []
                for b0 in bases:
                    n = f"{b0}~b{beta:g}~s{c:g}"
                    rr = [r for r in recs if r["subset"] == n]
                    if not rr or n not in old:
                        continue
                    pu = rr[0]["nested"]["per_unit"]
                    d.append(np.nanmean([old[n][u]["normalized"] - pu[u]["observable"]
                                         for u in pu if u in old[n]]))
                row.append(f"b{beta:g}: {_fmt(np.mean(d) if d else np.nan)}")
            L.append(f"- {bank}, c={c:g}: Delta(normalized - observable) " + ", ".join(row))
    p = cfg.dir("results") / "obs" / "DEVELOPMENT.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def _units_by_subset(recs):
    data = defaultdict(lambda: defaultdict(list))
    for r in recs:
        for u in r["units"]:
            data[r["subset"]][u["unit"]].append(u)
    return data


def test_report(cfg) -> Path:
    recs = _load(cfg, "test")
    o = cfg.observability
    a = o.alpha
    rng = np.random.default_rng(2027)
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
                 f"95% CP [{_fmt(v['cp_lower'])}, {_fmt(v['cp_upper'])}]")
    L += [f"- pooled: {k}/{n}; lower CP bound {_fmt(_cp_lower(k, n))} <= alpha: **{e1_pass}**", "",
          f"## E2: power (beta = 3, c = {o.snr:g}; validated rules, channels without a rule count as non-rejections)", "",
          f"- {k3}/{n3} rejected ({_fmt(k3 / max(n3, 1))}) >= {o.power_min}: **{e2_pass}**", ""]
    # E3: public benchmarks, Benjamini-Hochberg over all (subset, signal) pairs
    real = [r for r in seed0 if is_real(r["subset"])]
    pairs = [(r["subset"], t["signal"], t.get("p", np.nan), t.get("explained", np.nan),
              t.get("s_train"), t.get("s")) for r in real for t in r["validation"]]
    rej = _bh([p[2] for p in pairs], o.q)
    declared = set(tuple(x.split(":")) for x in o.declared)
    hit = [(s, sg) for (s, sg, *_), rr in zip(pairs, rej) if rr]
    found = declared & set(hit)
    e3_pass = len(found) >= o.declared_min
    out["E3"] = {"rejected": hit, "declared": sorted(declared), "found": sorted(found),
                 "pass": bool(e3_pass)}
    L += ["## E3: public benchmarks (BH q = %g)" % o.q, "",
          "| subset | signal | p | explained | s train | s test | BH |", "|---|---|---|---|---|---|---|"]
    for (s, sg, p, ex, st, se), rr in zip(pairs, rej):
        fs = lambda v: "--" if not v else "/".join(f"{x:+.2f}" for x in v)
        L.append(f"| {s} | {sg} | {_fmt(p, 4)} | {_fmt(ex)} | {fs(st)} | {fs(se)} | {'*' if rr else ''} |")
    L += ["", f"Declared pairs confirmed: {len(found)} of {len(declared)} "
              f"(criterion >= {o.declared_min}): **{e3_pass}**", ""]
    # P1: the observability layer does not worsen the black boxes
    data = _units_by_subset(recs)
    banks = (("C-MAPSS", o.cmapss_subsets), ("N-CMAPSS", list(cfg.ncmapss.subsets)))
    p1 = {}
    for kind in ("gbm", "mlp"):
        for bank, subs in banks:
            pt, ci = bootstrap_contrast(data, subs, kind, f"{kind}_obs", "post_mae", cfg.bootstrap, rng)
            p1[f"{kind}|{bank}"] = {"delta": pt, "ci": ci, "pass": bool(ci[0] > -o.delta)}
    p1_pass = all(v["pass"] for v in p1.values())
    out["P1"] = {"contrasts": p1, "pass": bool(p1_pass)}
    L += ["## P1: black box with the observability layer vs black box "
          "(Delta = MAE(black box) - MAE(with layer))", "",
          "| contrast | Delta | 95% CI | pass |", "|---|---|---|---|"]
    for k_, v in p1.items():
        L.append(f"| {k_} | {_fmt(v['delta'])} | [{_fmt(v['ci'][0])}, {_fmt(v['ci'][1])}] | {v['pass']} |")
    L += ["", f"Decision P1: **{p1_pass}**", ""]
    # descriptive: all methods
    allm = ["clock", "normalized", "observable", "gbm", "gbm_obs", "mlp", "mlp_obs"]
    L += ["## Post-onset MAE by subset (mean over seeds and units)", "",
          "| subset | " + " | ".join(allm) + " |", "|---|" + "---|" * len(allm)]
    means = {}
    for s in [x for x in data if is_real(x)]:
        row = {m: float(np.nanmean([r[m]["post_mae"] for u in data[s] for r in data[s][u] if m in r]))
               for m in allm}
        means[s] = row
        L.append(f"| {s} | " + " | ".join(_fmt(row[m]) for m in allm) + " |")
    out["means"] = means
    contr = {}
    for bank, subs in banks:
        for a_, b_ in (("normalized", "observable"), ("gbm", "observable"), ("mlp", "observable")):
            contr[f"{a_}-{b_}|{bank}"] = bootstrap_contrast(data, subs, a_, b_, "post_mae",
                                                            cfg.bootstrap, rng)
    out["contrasts"] = contr
    L += ["", "## Other contrasts (Delta = MAE(first) - MAE(second))", ""]
    for k_, (pt, ci) in contr.items():
        L.append(f"- {k_}: {_fmt(pt)} [{_fmt(ci[0])}, {_fmt(ci[1])}]")
    # controlled prognosis
    L += ["", "## Controlled: Delta(normalized - observable) by beta", ""]
    ctrlc = {}
    for c in cfg.controlled.snr_end:
        for bank, bases in (("C-MAPSS", o.cmapss_subsets), ("N-CMAPSS", list(cfg.ncmapss.subsets))):
            row = {}
            for beta in cfg.controlled.betas:
                subs = [f"{b0}~b{beta:g}~s{c:g}" for b0 in bases]
                row[f"{beta:g}"] = bootstrap_contrast(data, subs, "normalized", "observable",
                                                      "post_mae", cfg.bootstrap, rng)
            ctrlc[f"{bank}|c={c:g}"] = row
            L.append(f"- {bank}, c={c:g}: " + ", ".join(
                f"b{k_}: {_fmt(v[0])} [{_fmt(v[1][0])}, {_fmt(v[1][1])}]" for k_, v in row.items()))
    out["controlled"] = ctrlc
    d = cfg.dir("results") / "obs"
    (d / "TEST.json").write_text(json.dumps(out, indent=1, default=float))
    p = d / "TEST.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
