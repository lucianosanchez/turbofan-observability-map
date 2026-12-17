"""Robustness phase of the observability study.

1. Real-noise experiments: the residuals of four real signals, detrended
   within every unit and stratum (known operating condition in C-MAPSS,
   position within the flight in N-CMAPSS) so that no degradation response is
   left, plus a synthetic degradation response c s_beta(o) D. They test the
   calibration (beta = 0) and the power (beta = 3) of the rules with the serial
   and contextual structure of the real residuals.
2. Comparison with a varying-coefficient tree fitted directly (no latent
   classes), with the same internal validation and test.
3. Maps built on corrected parameters (temperatures / theta, pressures / delta,
   speeds / sqrt(theta), fuel flow / (delta sqrt(theta))).
4. Validation of the rules with other shapes of the degradation level (D^0.5,
   D^2).
5. A one-dimensional convolutional network, with and without the map.
Development (``robfit``) uses the training units only; test (``robeval``)
applies the criteria of configs/study.yaml (robustness) through ``robtest``.
"""

from __future__ import annotations

import copy
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import maintenance as MNT
from . import residuals as RES
from . import observability as OB
from . import obsstudy as OS
from . import prognosis as PR
from . import study as S
from .data import controlled
from .residuals import degradation_level

RN = "rn"      # name tag of the real-noise experiments: "<base>~rn~b<beta>~s<c>"


def is_rn(name):
    return f"~{RN}~" in name


def parse_rn(name):
    base, _, b, c = name.split("~")
    return base, float(b[1:]), float(c[1:])


def rn_names(cfg):
    return [f"{b}~{RN}~b{beta:g}~s{c:g}" for c in cfg.controlled.snr_end
            for b in cfg.controlled.base for beta in cfg.robustness.betas]


def real_names(cfg):
    return list(cfg.ncmapss.subsets) + list(cfg.cmapss.subsets)


def tasks(cfg):
    out = []
    for seed in cfg.seeds:
        for n in real_names(cfg):
            out.append((n, seed))
    for n in rn_names(cfg):
        out.append((n, cfg.seeds[0]))
    return out


# ---------------------------------------------------------------------------
# Real-noise experiments
# ---------------------------------------------------------------------------

def _strata(u, is_c):
    if is_c and u.known is not None:
        return u.known.astype(int)
    cyc = u.obs_cycle
    pos = np.zeros(len(cyc), dtype=int)
    _, inv = np.unique(cyc, return_inverse=True)
    for k in np.unique(inv):
        idx = np.flatnonzero(inv == k)
        pos[idx] = np.arange(len(idx))
    return pos


def rn_prepared(cfg, name, units, train):
    """Prepared residuals of the real-noise experiment for ``units``; scales
    and standardizations come from the training units."""
    base, beta, c = parse_rn(name)
    is_c = S.is_cmapss(base)
    b, m = S.bench(cfg, base), cfg.model
    hm = RES.healthy_model(train, m.healthy_cycles)
    res_tr = RES.residual_units(train, hm)
    early = np.vstack([x.sig[x.obs_cycle < m.healthy_cycles] for x in res_tr])
    sig_scale = np.where(early.std(0) > 1e-12, early.std(0), 1.0)
    op_mean, op_std = RES.op_stats(train)
    jv = 0 if is_c else b.op_vars.index("TRA")
    ch = list(range(cfg.robustness.n_channels))

    def noise(us):
        out = []
        for u, x in zip(us, RES.residual_units(us, hm)):
            r = x.sig[:, ch] / sig_scale[ch]
            D = degradation_level(u)
            st = _strata(u, is_c)
            e = np.zeros_like(r)
            for k in np.unique(st):
                idx = st == k
                A = np.column_stack([np.ones(idx.sum()), D[idx]])
                coef, *_ = np.linalg.lstsq(A, r[idx], rcond=None)
                e[idx] = r[idx] - A @ coef
            out.append(e)
        return out

    e_tr = np.vstack(noise(train))
    e_sd = np.where(e_tr.std(0) > 1e-12, e_tr.std(0), 1.0)
    v_tr = np.concatenate([u.op[:, jv] for u in train])
    vm, vs = v_tr.mean(), v_tr.std() if v_tr.std() > 0 else 1.0
    sbar = np.mean(np.exp(beta * (v_tr - vm) / vs))
    r, D, Z, E, C = [], [], [], [], []
    for u, e in zip(units, noise(units)):
        d = degradation_level(u)
        s = np.exp(beta * (u.op[:, jv] - vm) / vs) / sbar
        r.append(e / e_sd + c * (s * d)[:, None])
        D.append(d); Z.append((u.op - op_mean) / op_std)
        E.append(u.obs_cycle < b.baseline_cycles); C.append(u.obs_cycle.copy())
    return OB.Prepared(r, D, Z, E, C)


def _crossfit(cfg, P, builder, gate, scheme="period"):
    o = cfg.observability
    n = len(P.r)
    folds = RES.unit_folds(n, cfg.model.folds)
    p = P.r[0].shape[1]
    G = [[None] * n for _ in range(p)]
    for held in folds:
        inner = OB.subset_P(P, [i for i in range(n) if i not in set(held)])
        rules, _ = OB.fit_rules_P(inner, K=2, depth=o.depth, d_min=o.d_min,
                                  gate_alpha=o.gate_alpha if gate else None,
                                  gate_folds=cfg.model.folds, gate_perm=o.gate_perm,
                                  builder=builder, scheme=scheme)
        for j in range(p):
            for i in held:
                G[j][i] = rules[j].groups(P.Z[i])
    rng = np.random.default_rng(11)
    out = []
    for j in range(p):
        if all(len(np.unique(g)) < 2 for g in G[j]):
            out.append({"j": j, "p": float("nan"), "rule": False})
            continue
        t = OB.permutation_test(P, j, G[j], 2, o.n_perm, rng, scheme=scheme)
        t.update({"j": j, "rule": True, "explained": OB.explained_fraction(P, j, G[j], 2)})
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# Corrected parameters
# ---------------------------------------------------------------------------

THETA_REF, DELTA_REF = 518.67, 14.696


def corrected_units(cfg, name):
    """Units whose signals are corrected to standard-day conditions."""
    import pandas as pd
    from .data import cmapss
    from .data.observations import build_units
    if S.is_cmapss(name):
        c = cfg.cmapss
        df = cmapss.load_subset(cfg.dir("cmapss"), name, rul_max=c.rul_cap, seed=0)
        sig, op = c.signals, c.op_vars
    else:
        n = cfg.ncmapss
        df = pd.read_csv(S.ncmapss_csv(cfg, name))
        sig, op = n.signals, n.op_vars
    df = df.copy()
    th = df["T2"].to_numpy(float) / THETA_REF
    de = df["P2"].to_numpy(float) / DELTA_REF
    for s in sig:
        if s.startswith("T"):
            df[s] = df[s] / th
        elif s.startswith("P"):
            df[s] = df[s] / de
        elif s in ("Nf", "Nc"):
            df[s] = df[s] / np.sqrt(th)
        elif s == "Wf":
            df[s] = df[s] / (de * np.sqrt(th))
        elif s == "phi":
            df[s] = df[s] / np.sqrt(th)
    return build_units(df, op, sig, known_col="Fc" if S.is_cmapss(name) else None)


def map_variant(cfg, name, units, variant):
    o, m, b = cfg.observability, cfg.model, S.bench(cfg, name)
    hm = RES.healthy_model(units, m.healthy_cycles)
    builder = "direct" if variant == "direct" else "latent"
    M, P = OB.fit_map(units, hm, m.healthy_cycles, b.baseline_cycles, K=2, depth=o.depth,
                      d_min=o.d_min, seed=0, gate_alpha=o.gate_alpha, gate_folds=m.folds,
                      gate_perm=o.gate_perm, builder=builder)
    return M, P


def _crossfit_units(cfg, name, units, variant):
    o = cfg.observability
    folds = RES.unit_folds(len(units), cfg.model.folds)
    M, P = map_variant(cfg, name, units, variant)
    p = len(M.rules)
    G = [[None] * len(units) for _ in range(p)]
    for held in folds:
        inner = [u for i, u in enumerate(units) if i not in set(held)]
        Mi, _ = map_variant(cfg, name, inner, variant)
        Ph = M.prepare([units[i] for i in held])
        for j in range(p):
            for i, g in zip(held, Mi.groups(Ph, j)):
                G[j][i] = g
    rng = np.random.default_rng(13)
    out = []
    for j in range(p):
        if all(len(np.unique(g)) < 2 for g in G[j]):
            out.append({"j": j, "p": float("nan"), "rule": False})
            continue
        t = OB.permutation_test(P, j, G[j], 2, o.n_perm, rng)
        t.update({"j": j, "rule": True, "explained": OB.explained_fraction(P, j, G[j], 2)})
        out.append(t)
    return M, P, out


# ---------------------------------------------------------------------------
# Fit (development) and evaluate (test)
# ---------------------------------------------------------------------------

def rob_fit(cfg, name, seed):
    o = cfg.observability
    out = {"subset": name, "seed": seed}
    obj = {}
    if is_rn(name):
        base = parse_rn(name)[0]
        units = S.load_units(cfg, base)
        train, _ = S.split(cfg, base, units)
        P = rn_prepared(cfg, name, train, train)
        for key, builder, gate in (("latent_raw", "latent", False), ("latent", "latent", True),
                                   ("direct", "direct", True)):
            rules, g = OB.fit_rules_P(copy.deepcopy(P), K=2, depth=o.depth, d_min=o.d_min,
                                      gate_alpha=o.gate_alpha if gate else None,
                                      gate_folds=cfg.model.folds, gate_perm=o.gate_perm,
                                      builder=builder)
            obj[key] = rules
            out[f"crossfit_{key}"] = _crossfit(cfg, P, builder, gate)
        return {"rules": obj, "summary": out}
    units = S.load_units(cfg, name)
    train, _ = S.split(cfg, name, units)
    sn = OS.signal_names(cfg, name)
    if seed == cfg.seeds[0]:
        for variant, us in (("direct", train), ("corrected", None)):
            if variant == "corrected":
                us = S.split(cfg, name, corrected_units(cfg, name))[0]
            M, P, cross = _crossfit_units(cfg, name, us, variant)
            for t in cross:
                t["signal"] = sn[t["j"]]
            obj[variant] = M
            out[f"crossfit_{variant}"] = cross
            out[f"rules_{variant}"] = [OB.rule_lines(M, j, S.bench(cfg, name).op_vars, sn[j])
                                       for j in range(len(M.rules))]
    # convolutional network, with and without the map
    M, _ = OS.fit_map(cfg, name, train)
    folds = RES.unit_folds(len(train), cfg.model.folds)
    fold_maps = [OS.fit_map(cfg, name, [u for i, u in enumerate(train) if i not in set(h)])[0]
                 for h in folds]
    b = S.bench(cfg, name)
    per_unit = defaultdict(dict)
    for meth, use in (("cnn", False), ("cnn_obs", True)):
        mod = PR.ConvNet(M, use, b.half_life, seed).fit(train)
        oof = [None] * len(train)
        for held, Mf in zip(folds, fold_maps):
            tr = [u for i, u in enumerate(train) if i not in set(held)]
            f = PR.ConvNet(Mf, use, b.half_life, seed).fit(tr)
            for i, pr in zip(held, f.predict([train[i] for i in held])):
                oof[i] = pr
                u = train[i]
                per_unit[u.unit][meth] = RES.post_mae(pr, u.rul, PR._post(u))
        mod.oof = oof
        obj[meth] = mod
    out["nested"] = {"per_unit": per_unit}
    return {"models": obj, "summary": out}


def rob_path(cfg, name, seed, kind="fits", ext="pkl"):
    d = cfg.dir("results") / "rob" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{name}__seed{seed}.{ext}"


def save_fit(cfg, name, seed, fit):
    with open(rob_path(cfg, name, seed), "wb") as fh:
        pickle.dump(fit, fh)
    rob_path(cfg, name, seed, ext="json").write_text(json.dumps(fit["summary"], indent=1,
                                                                default=float))


def load_fit(cfg, name, seed):
    with open(rob_path(cfg, name, seed), "rb") as fh:
        return pickle.load(fh)


def rob_evaluate(cfg, name, seed, fit):
    o = cfg.observability
    out = {"subset": name, "seed": seed}
    if is_rn(name):
        base = parse_rn(name)[0]
        units = S.load_units(cfg, base)
        train, test = S.split(cfg, base, units)
        P = rn_prepared(cfg, name, test, train)
        for key, rules in fit["rules"].items():
            out[f"validation_{key}"] = OB.validate_P(rules, P, o.n_perm, seed=31)
        return out
    units = S.load_units(cfg, name)
    train, test = S.split(cfg, name, units)
    sn = OS.signal_names(cfg, name)
    if seed == cfg.seeds[0]:
        M = fit["models"]["direct"]
        out["validation_direct"] = OB.validate_map(M, test, o.n_perm, seed=41)
        Mc = fit["models"]["corrected"]
        test_c = S.split(cfg, name, corrected_units(cfg, name))[1]
        out["validation_corrected"] = OB.validate_map(Mc, test_c, o.n_perm, seed=43)
        Mo = OS.load_fit(cfg, name, seed)["map"]
        for gname, gam in (("D05", 0.5), ("D2", 2.0)):
            out[f"validation_{gname}"] = OB.validate_map(Mo, test, o.n_perm, seed=47, D_power=gam)
        for k in [x for x in out if x.startswith("validation_")]:
            for v in out[k]:
                v["signal"] = sn[v["j"]]
    dc = cfg.decision
    args = (dc.lead, dc.c_f, dc.c_p, dc.c_e)
    records = {u.unit: {"unit": u.unit} for u in test}
    for meth in ("cnn", "cnn_obs"):
        f = fit["models"][meth]
        theta = MNT.calibrate_theta(f.oof, [u.rul for u in train], *args)
        for u, p in zip(test, f.predict(test)):
            cost, fail, waste = MNT.unit_cost(p, u.rul, theta, *args)
            records[u.unit][meth] = {"post_mae": RES.post_mae(p, u.rul, PR._post(u)),
                                     "fail": float(fail), "waste": waste, "cost": cost}
    out["units"] = list(records.values())
    return out


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------

def _load(cfg, kind):
    d = cfg.dir("results") / "rob" / kind
    return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]


def _rate(ts):
    ps = np.array([t["p"] for t in ts if t.get("rule")], float)
    ps = ps[np.isfinite(ps)]
    return int((ps < 0.05).sum()), int(ps.size)


def _rate_all(ts):
    """Rejections over all channels (a channel without a rule is a non-rejection)."""
    k = sum(1 for t in ts if t.get("rule") and np.isfinite(t.get("p", np.nan)) and t["p"] < 0.05)
    return int(k), int(len(ts))


def dev_report(cfg):
    recs = _load(cfg, "fits")
    L = ["# Robustness phase: development report (training units only)", ""]
    L += ["## Real-noise experiments: cross-fitted rejection rates at 5%", "",
          "| bank | c | beta | latent, no gate (rules) | latent (all channels) | direct (all channels) |",
          "|---|---|---|---|---|---|"]
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        if not is_rn(r["subset"]):
            continue
        base, beta, c = parse_rn(r["subset"])
        bank = "C-MAPSS" if S.is_cmapss(base) else "N-CMAPSS"
        for key, fn in (("latent_raw", _rate), ("latent", _rate_all), ("direct", _rate_all)):
            k, n = fn(r[f"crossfit_{key}"])
            agg[(bank, c, beta)][key][0] += k; agg[(bank, c, beta)][key][1] += n
    for k in sorted(agg):
        v = agg[k]
        L.append(f"| {k[0]} | {k[1]:g} | {k[2]:g} | " + " | ".join(
            f"{v[x][0]}/{v[x][1]}" for x in ("latent_raw", "latent", "direct")) + " |")
    L += ["", "## Public benchmarks: cross-fitted tests, direct tree and corrected parameters", ""]
    for r in recs:
        if is_rn(r["subset"]) or r["seed"] != cfg.seeds[0]:
            continue
        for v in ("direct", "corrected"):
            sig = [(t["signal"], round(t["p"], 3), round(t.get("explained", 0), 2))
                   for t in r[f"crossfit_{v}"] if t.get("rule")]
            L.append(f"- {r['subset']} {v}: {sig}")
    L += ["", "## Convolutional network, nested CV (post-onset MAE)", ""]
    for bank, subs in (("FD002+FD004", ["FD002", "FD004"]), ("FD001+FD003", ["FD001", "FD003"]),
                       ("N-CMAPSS", list(cfg.ncmapss.subsets))):
        vals = defaultdict(list)
        for s in subs:
            per = defaultdict(list)
            for r in recs:
                if r["subset"] == s and "nested" in r:
                    for d in r["nested"]["per_unit"].values():
                        for m, x in d.items():
                            per[m].append(x)
            for m, x in per.items():
                vals[m].append(np.nanmean(x))
        L.append(f"- {bank}: " + ", ".join(f"{m} {np.mean(x):.2f}" for m, x in sorted(vals.items())))
    p = cfg.dir("results") / "rob" / "DEVELOPMENT.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def test_report(cfg):
    bootstrap_contrast = OS.bootstrap_contrast
    recs = _load(cfg, "test")
    R = cfg.robustness
    a = cfg.observability.alpha
    out = {}
    L = ["# Robustness phase: test report", "",
         "Criteria fixed from results/rob/DEVELOPMENT.md (configs/study.yaml, robustness).", ""]
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in recs:
        if not is_rn(r["subset"]):
            continue
        base, beta, c = parse_rn(r["subset"])
        bank = "C-MAPSS" if S.is_cmapss(base) else "N-CMAPSS"
        for key, fn in (("latent_raw", _rate), ("latent", _rate_all), ("direct", _rate_all)):
            k, n = fn(r[f"validation_{key}"])
            agg[(bank, c, beta)][key][0] += k; agg[(bank, c, beta)][key][1] += n
    out["real_noise"] = {f"{k[0]}|{k[1]:g}|{k[2]:g}": dict(v) for k, v in agg.items()}
    # R1: false rules of the whole procedure (internal validation + test) with
    # real noise and no differences: validated rules, all channels
    k0 = sum(v["latent"][0] for kk, v in agg.items() if kk[2] == 0)
    n0 = sum(v["latent"][1] for kk, v in agg.items() if kk[2] == 0)
    r1 = n0 > 0 and OS._cp_lower(k0, n0) <= a
    kr = sum(v["latent_raw"][0] for kk, v in agg.items() if kk[2] == 0)
    nr = sum(v["latent_raw"][1] for kk, v in agg.items() if kk[2] == 0)
    out["R1_raw"] = {"rejected": kr, "n": nr, "cp_lower": OS._cp_lower(kr, nr),
                     "cp_upper": OS._cp_upper(kr, nr)}
    k3 = sum(v["latent"][0] for kk, v in agg.items() if kk[2] == 3 and kk[1] == R.snr)
    n3 = sum(v["latent"][1] for kk, v in agg.items() if kk[2] == 3 and kk[1] == R.snr)
    r2 = n3 > 0 and k3 / n3 >= R.power_min
    out["R1"] = {"rejected": k0, "n": n0, "pass": bool(r1)}
    out["R2"] = {"rejected": k3, "n": n3, "pass": bool(r2)}
    L += ["## Real-noise experiments (rejections at 5%)", "",
          "| bank | c | beta | latent, no gate (rules) | latent (all channels) | direct (all channels) |",
          "|---|---|---|---|---|---|"]
    for k in sorted(agg):
        v = agg[k]
        L.append(f"| {k[0]} | {k[1]:g} | {k[2]:g} | " + " | ".join(
            f"{v[x][0]}/{v[x][1]}" for x in ("latent_raw", "latent", "direct")) + " |")
    L += ["", f"R1 (beta = 0, validated rules, all channels): {k0}/{n0}, "
              f"lower CP bound {OS._cp_lower(k0, n0):.3f} <= {a}: **{r1}**",
          f"Descriptive: rules before the internal validation, beta = 0: {kr}/{nr} "
          f"(95% CP {OS._cp_lower(kr, nr):.3f}-{OS._cp_upper(kr, nr):.3f})",
          f"R2 (power, beta = 3, c = {R.snr:g}, validated rules): {k3}/{n3} >= {R.power_min}: **{r2}**", ""]
    # public benchmarks: direct tree, corrected parameters, other shapes of D
    real = [r for r in recs if not is_rn(r["subset"]) and r["seed"] == cfg.seeds[0]]
    for key in ("direct", "corrected", "D05", "D2"):
        pairs = [(r["subset"], t["signal"], t.get("p", np.nan), t.get("explained", np.nan))
                 for r in real for t in r.get(f"validation_{key}", [])]
        rej = OS._bh([p[2] for p in pairs], cfg.observability.q)
        hits = [(s, sg, round(p, 4), round(ex, 3)) for (s, sg, p, ex), rr in zip(pairs, rej) if rr]
        out[key] = hits
        L += [f"## {key}: pairs rejected after BH: {len(hits)}", ""] + [f"- {h}" for h in hits] + [""]
    # convolutional network
    data = OS._units_by_subset([r for r in recs if not is_rn(r["subset"])])
    rng = np.random.default_rng(2028)
    p2 = {}
    for bank, subs in (("C-MAPSS", cfg.observability.cmapss_subsets), ("N-CMAPSS", list(cfg.ncmapss.subsets))):
        pt, ci = bootstrap_contrast(data, subs, "cnn", "cnn_obs", "post_mae", cfg.bootstrap, rng)
        p2[bank] = {"delta": pt, "ci": ci, "pass": bool(ci[0] > -cfg.observability.delta)}
    out["P2"] = p2
    L += ["## P2: convolutional network with the map vs without (Delta = MAE(cnn) - MAE(cnn_obs))", ""]
    for k, v in p2.items():
        L.append(f"- {k}: {v['delta']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}] pass {v['pass']}")
    L += ["", "## Post-onset MAE of the convolutional network by subset", ""]
    for s in sorted(data):
        row = {m: np.nanmean([r[m]["post_mae"] for u in data[s] for r in data[s][u] if m in r])
               for m in ("cnn", "cnn_obs")}
        L.append(f"- {s}: cnn {row['cnn']:.2f}, cnn_obs {row['cnn_obs']:.2f}")
    d = cfg.dir("results") / "rob"
    (d / "TEST.json").write_text(json.dumps(out, indent=1, default=float))
    p = d / "TEST.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p
