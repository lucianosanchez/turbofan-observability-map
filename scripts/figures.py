"""Figures of the article, from the outputs of the study (no new computation).

    python scripts/figures.py [--config configs/study.yaml] [--lang en|es]

Writes to results/figures/:

* fig-map.pdf: the observability map on the test units. (a) C-MAPSS FD002 and
  FD004: for every signal whose rule was confirmed on the test units, the
  sensitivity to degradation in each of the six operating conditions, relative
  to the sensitivity of the drift that mixes all periods. (b) N-CMAPSS: the
  same along the throttle resolver angle (TRA).
* fig-calibration.pdf: rejection rate of the rules in the controlled
  experiments (test units) as a function of beta.

Requires results/obs/fits, results/obs/test, results/obs/TEST.json and
results/rob/TEST.json (scripts obs_dev.sh, obs_test.sh and rob_test.sh).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opctx import obsstudy as OS            # noqa: E402
from opctx import study as S                # noqa: E402
from opctx.data import controlled           # noqa: E402

TEXT = {
    "en": {
        "rel": "Sensitivity relative to the drift that mixes all periods",
        "opp": "opposite sign",
        "a": "(a) C-MAPSS FD002 and FD004: by operating condition",
        "b": "(b) N-CMAPSS: by throttle resolver angle",
        "tra": "TRA (deg)",
        "s": "test sensitivities",
        "hist_c": "{} Histories of FD002 and FD004",
        "hist_n": "{} Histories of N-CMAPSS",
        "yl": "Fraction of channels\nrejected at 5%",
        "val": "c = {:g}, validated rules",
        "raw": "c = {:g}, β = 0, rules before the internal validation",
    },
    "es": {
        "rel": "Sensibilidad relativa a la de la deriva que mezcla todos los periodos",
        "opp": "signo opuesto",
        "a": "(a) C-MAPSS FD002 y FD004: por condición de operación",
        "b": "(b) N-CMAPSS: por ángulo de la palanca de gases",
        "tra": "TRA (grados)",
        "s": "sensibilidades en test",
        "hist_c": "{} Historias de FD002 y FD004",
        "hist_n": "{} Historias de N-CMAPSS",
        "yl": "Proporción de canales\ncon rechazo al 5 %",
        "val": "c = {:g}, reglas validadas",
        "raw": "c = {:g}, β = 0, reglas sin validación interna",
    },
}

SIGNAL_TEX = {"T24": r"$T_{24}$", "T30": r"$T_{30}$", "T48": r"$T_{48}$", "T50": r"$T_{50}$",
              "P30": r"$P_{30}$", "Ps30": r"$P_{s30}$", "phi": r"$\phi$", "Nf": r"$N_f$",
              "Nc": r"$N_c$", "Wf": r"$W_f$"}

# diverging ramp: blue (less sensitive) - neutral gray - red (more sensitive)
DIVERGING = ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c0b4", "#ef7a63", "#b3262a"]
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
SERIES = ["#257de0", "#f47230"]     # categorical slots 1 and 2
R_MAX = 3.0                          # colour scale: ratios from 1/R_MAX to R_MAX


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "mathtext.default": "regular",
    })


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("div", DIVERGING)


def _colour(r, cmap):
    """Colour of a ratio r on a log scale centred at 1; None for opposite sign."""
    if not np.isfinite(r) or r <= 0:
        return None
    x = np.log(np.clip(r, 1 / R_MAX, R_MAX)) / np.log(R_MAX)       # in [-1, 1]
    return cmap(0.5 + 0.5 * x)


def _confirmed(cfg):
    e3 = json.loads((cfg.dir("results") / "obs" / "TEST.json").read_text())["E3"]["rejected"]
    corrected = json.loads((cfg.dir("results") / "rob" / "TEST.json").read_text())["corrected"]
    persist = {(a, b) for a, b, *_ in corrected}
    return [tuple(x) for x in e3], persist


def _ratios(cfg, name, signal, seed=0):
    """Ratio s_g / s_mixed for every test period of one (subset, signal) pair,
    with the test units' operating variables."""
    fit = pickle.loads(OS.obs_path(cfg, name, seed).read_bytes())
    M = fit["map"]
    val = json.loads(OS.obs_path(cfg, name, seed, kind="test", ext="json").read_text())["validation"]
    j = list(S.bench(cfg, name).signals).index(signal)
    v = next(x for x in val if x["j"] == j)
    s, w = np.asarray(v["s"], float), np.asarray(v["freq_eval"], float)
    s_mix = float(np.sum(w * s))
    _, test = S.split(cfg, name, S.load_units(cfg, name))
    P = M.prepare(test)
    g = np.concatenate(M.groups(P, j)).astype(int)
    op = np.vstack([u.op for u in test])
    known = np.concatenate([u.known for u in test]) if test[0].known is not None else None
    return s[g] / s_mix, op, known, s


def _label(name, signal, persist):
    mark = "" if (name, signal) in persist else "°"
    return f"{name} {SIGNAL_TEX.get(signal, signal)}{mark}"


def fig_map(cfg, lang, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    T = TEXT[lang]
    _style()
    cmap = _cmap()
    pairs, persist = _confirmed(cfg)
    cm = [p for p in pairs if S.is_cmapss(p[0])]
    nc = [p for p in pairs if not S.is_cmapss(p[0])]
    fig = plt.figure(figsize=(6.6, 6.2))
    gs = fig.add_gridspec(4, 1, height_ratios=[len(cm) + 1.4, len(nc) + 0.9, 0.55, 0.3],
                          hspace=0.42)

    # (a) C-MAPSS: six operating conditions
    ax = fig.add_subplot(gs[0])
    cols, rows = None, []
    for name, sig in cm:
        r, op, known, s = _ratios(cfg, name, sig)
        conds = sorted(np.unique(known), key=lambda k: tuple(op[known == k].mean(0)))
        centres = [op[known == k].mean(0) for k in conds]
        order = np.argsort([c[0] for c in centres])
        if cols is None:
            cols = [centres[i] for i in order]
        cells = []
        for i in order:
            m = known == conds[i]
            share = np.mean(r[m] == r[m][0])
            cells.append((float(np.mean(r[m])), bool(share < 0.98)))
        rows.append((_label(name, sig, persist), cells, s))
    for i, (lab, cells, s) in enumerate(rows):
        for k, (val, mixed) in enumerate(cells):
            c = _colour(val, cmap)
            ax.add_patch(Rectangle((k + 0.04, i + 0.06), 0.92, 0.88, facecolor=c or "#ffffff",
                                   hatch=None if c else "////", edgecolor="#ffffff" if c else INK2,
                                   linewidth=0.8))
            ax.text(k + 0.5, i + 0.5, f"{val:.1f}" + ("*" if mixed else ""), ha="center",
                    va="center", fontsize=7, color=INK)
        ax.text(len(cells) + 0.12, i + 0.5, " / ".join(f"{x:+.2f}" for x in s),
                va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5, [r[0] for r in rows])
    ax.set_xticks(np.arange(len(cols)) + 0.5,
                  [f"{c[0]:.0f} kft\nM {c[1]:.2f}\nTRA {c[2]:.0f}" for c in cols])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(T["a"], loc="left", fontsize=8.5, pad=34)
    ax.text(len(cols) + 0.12, -0.15, T["s"], fontsize=6.5, color=INK2, va="bottom")

    # (b) N-CMAPSS: along TRA
    ax = fig.add_subplot(gs[1])
    jt = list(cfg.ncmapss.op_vars).index("TRA")
    edges = np.arange(0, 102, 2.0)
    for i, (name, sig) in enumerate(nc):
        r, op, _, s = _ratios(cfg, name, sig)
        tra = op[:, jt]
        b = np.digitize(tra, edges) - 1
        for k in range(len(edges) - 1):
            m = b == k
            if m.sum() < 5:
                continue
            val = float(np.mean(r[m]))
            c = _colour(val, cmap)
            ax.add_patch(Rectangle((edges[k], i + 0.12), edges[k + 1] - edges[k], 0.76,
                                   facecolor=c or "#ffffff", hatch=None if c else "////",
                                   edgecolor=c or INK2, linewidth=0.3 if c else 0.6))
        ax.text(101.5, i + 0.5, " / ".join(f"{x:+.2f}" for x in s), va="center",
                fontsize=6.5, color=INK2)
    ax.set_xlim(0, 100); ax.set_ylim(len(nc), 0)
    ax.set_yticks(np.arange(len(nc)) + 0.5, [_label(n, g, persist) for n, g in nc])
    ax.set_xticks(np.arange(0, 101, 10))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlabel(T["tra"])
    ax.set_title(T["b"], loc="left", fontsize=8.5, pad=12)
    ax.text(101.5, -0.15, T["s"], fontsize=6.5, color=INK2, va="bottom")

    # colour scale
    ax = fig.add_subplot(gs[3])
    xs = np.linspace(-1, 1, 200)
    for a, b_ in zip(xs[:-1], xs[1:]):
        ax.add_patch(Rectangle((a, 0), b_ - a, 1, facecolor=cmap(0.5 + 0.25 * (a + b_)),
                               edgecolor="none"))
    ax.add_patch(Rectangle((1.12, 0), 0.18, 1, facecolor="#ffffff", hatch="////",
                           edgecolor=INK2, linewidth=0.6))
    ax.text(1.34, 0.5, T["opp"], va="center", fontsize=7)
    ticks = [1 / 3, 1 / 2, 1, 2, 3]
    ax.set_xticks([np.log(t) / np.log(R_MAX) for t in ticks], ["1/3", "1/2", "1", "2", "3"])
    ax.set_yticks([])
    ax.set_xlim(-1, 1.9); ax.set_ylim(0, 1)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=2)
    ax.set_title(T["rel"], loc="left", fontsize=7.5, color=INK)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_calibration(cfg, lang, out):
    import matplotlib.pyplot as plt
    from scipy.stats import beta as B
    T = TEXT[lang]
    _style()
    d = cfg.dir("results") / "obs" / "test"
    recs = [json.loads(p.read_text()) for p in sorted(d.glob(f"*__seed{cfg.seeds[0]}.json"))]
    a = cfg.observability.alpha

    def rate(bank, beta, c, key, only_rules):
        k = n = 0
        for r in recs:
            if not controlled.is_controlled(r["subset"]):
                continue
            base, b_, c_ = controlled.parse(r["subset"])
            if S.is_cmapss(base) != (bank == "C") or b_ != beta or c_ != c:
                continue
            for t in r.get(key, []):
                if t.get("rule"):
                    p = t["p"]
                    if np.isfinite(p):
                        n += 1; k += int(p < a)
                elif not only_rules:
                    n += 1
        lo = 0.0 if k == 0 else B.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else B.ppf(0.975, k + 1, n - k)
        return k / max(n, 1), lo, hi

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    betas = list(cfg.controlled.betas)
    for ax, bank, title in ((axes[0], "C", T["hist_c"].format("(a)")),
                            (axes[1], "N", T["hist_n"].format("(b)"))):
        for ci, c in enumerate(cfg.controlled.snr_end):
            off = (ci - 0.5) * 0.12
            v = [rate(bank, b, c, "validation", False) for b in betas]
            x = np.array(betas, float) + off
            y = np.array([t[0] for t in v])
            ax.errorbar(x, y, yerr=[y - [t[1] for t in v], [t[2] for t in v] - y],
                        color=SERIES[ci], marker="o", ms=4, lw=1.6, capsize=2, elinewidth=1,
                        label=T["val"].format(c))
            r0 = rate(bank, 0.0, c, "validation_raw", True)
            ax.errorbar([0 - 0.18 + 2 * off], [r0[0]], yerr=[[r0[0] - r0[1]], [r0[2] - r0[0]]],
                        color=SERIES[ci], marker="s", ms=4, mfc="white", lw=0, capsize=2,
                        elinewidth=1, label=T["raw"].format(c))
        ax.axhline(a, color=INK2, lw=0.8, ls="--")
        ax.text(betas[-1] + 0.3, a + 0.02, "5 %", fontsize=7, color=INK2, ha="right")
        ax.set_xticks(betas)
        ax.set_xlabel("β")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=8.5)
    axes[0].set_ylabel(T["yl"])
    h, lab = axes[0].get_legend_handles_labels()
    order = [0, 2, 1, 3]
    fig.subplots_adjust(bottom=0.3)
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.0), fontsize=7)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "study.yaml"))
    ap.add_argument("--lang", default="en", choices=sorted(TEXT))
    a = ap.parse_args(argv)
    cfg = S.StudyConfig.load(a.config)
    d = cfg.dir("results") / "figures"
    d.mkdir(parents=True, exist_ok=True)
    sfx = "" if a.lang == "en" else f"-{a.lang}"
    fig_map(cfg, a.lang, d / f"fig-map{sfx}.pdf")
    fig_calibration(cfg, a.lang, d / f"fig-calibration{sfx}.pdf")
    print(f"[figures] {d}")


if __name__ == "__main__":
    main()
