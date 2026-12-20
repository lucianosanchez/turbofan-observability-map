"""Figure 1 of the article: averaging residuals over operating points can dilute
or cancel the response to degradation.

Top panels: sensitivities estimated on the test engines of the repeated run
(reports of the repository).
  (a) corrected static pressure at the HPC outlet, FD002 (standard-day map):
      +5.25 for Mach > 0.771, +2.41 elsewhere; 39.6% of the test periods have
      Mach > 0.771.
  (b) HPC outlet temperature T30, DS04 (main map): -1.27 above 54.4% TRA,
      +1.25 at or below; 64.3% of the test periods lie above 54.4%.
  The dashed line is the mean of the two slopes weighted by those shares.
Bottom panels: synthetic histories of one engine each, built with the fitted
slopes and approximately the observed shares, a linear degradation index from onset to failure and
unit-variance Gaussian noise. Trends are exponentially weighted moving averages
(half-lives of 10 and 5 cycles, as in the study).

Usage: python3 fig_dilution.py  -> fig-dilution.pdf
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

INK, GREY, GRID = "#1a1a1a", "#666666", "#e6e6e6"
HIGH, LOW = "#d9622b", "#2f6fb3"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "axes.edgecolor": GREY, "xtick.color": GREY,
    "ytick.color": GREY, "axes.labelcolor": INK, "text.color": INK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42,
})
rng = np.random.default_rng(11)
fmt = lambda v: f"{v:+.2f}".replace("-", "\u2212")

# ---- estimates on the test engines ------------------------------------------
# Inputs rounded to four decimals from the repeated run, seed 0.
# FD002: rob/test/FD002__seed0.json, validation_corrected, Ps30.
# DS04: obs/test/DS04__seed0.json, validation, T30.
P_HIGH, P_LOW, P_SHARE, MACH_THR = 5.2484, 2.4119, 0.3963, 0.771
T_HIGH, T_LOW, T_SHARE, TRA_THR = -1.2736, 1.2478, 0.6433, 54.4
conds = [(0, 0.00), (10, 0.25), (20, 0.70), (25, 0.62), (35, 0.84), (42, 0.84)]
avg_p = P_SHARE * P_HIGH + (1 - P_SHARE) * P_LOW
avg_t = T_SHARE * T_HIGH + (1 - T_SHARE) * T_LOW

# ---- synthetic engine 1: one period per cycle, six conditions -----------------
T1, tau1 = 260, 135
D1 = np.clip((np.arange(T1) - tau1) / (T1 - tau1), 0, 1)
prob = np.array([1, 1, 1, 1, 0, 0]) * (1 - P_SHARE) / 4 + np.array([0, 0, 0, 0, 1, 1]) * P_SHARE / 2
mach1 = np.array([conds[k][1] for k in rng.choice(6, T1, p=prob)])
in1 = mach1 > MACH_THR
s1 = np.where(in1, P_HIGH, P_LOW)
y1 = s1 * D1 + rng.normal(0, 1, T1)
cyc1 = np.arange(T1)

# ---- synthetic engine 2: ten ordered power bands per flight -------------------
T2, tau2, nper = 80, 22, 10
levels = np.array([28, 36, 44, 54.0, 56, 60, 65, 71, 78, 86], float)
tra2 = np.concatenate([np.sort(levels + rng.normal(0, 1.5, nper)) for _ in range(T2)])
cyc2 = np.repeat(np.arange(T2), nper)
D2 = np.repeat(np.clip((np.arange(T2) - tau2) / (T2 - tau2), 0, 1), nper)
in2 = tra2 > TRA_THR
s2 = np.where(in2, T_HIGH, T_LOW)
y2 = s2 * D2 + rng.normal(0, 1, tra2.size)


def ewma(y, cyc, mask, T, h):
    rho = 2 ** (-1 / h)
    out, num, den = np.full(T, np.nan), 0.0, 0.0
    for c in range(T):
        sel = mask & (cyc == c)
        num = rho * num + y[sel].sum()
        den = rho * den + sel.sum()
        out[c] = num / den if den > 0 else np.nan
    out[:h] = np.nan
    return out


fig, axs = plt.subplots(2, 2, figsize=(6.4, 5.4))
(ax_a, ax_b), (ax_c, ax_d) = axs

# (a) static pressure by operating condition ----------------------------------
x = np.arange(6)
vals = [P_HIGH if m > MACH_THR else P_LOW for _, m in conds]
ax_a.bar(x, vals, width=0.62, color=[HIGH if m > MACH_THR else LOW for _, m in conds])
for xi, v in zip(x, vals):
    ax_a.text(xi, v + 0.1, fmt(v), ha="center", va="bottom", fontsize=6.5)
ax_a.axhline(avg_p, color=GREY, lw=0.9, ls=(0, (4, 2)))
ax_a.text(-0.45, avg_p + 0.12, f"mean {fmt(avg_p)}", fontsize=6.5,
          color=GREY, va="bottom")
ax_a.set_xticks(x, [f"{a}\n{m:.2f}" for a, m in conds])
ax_a.set_xlabel("Altitude (kft) and Mach number")
ax_a.set_ylabel("Sensitivity")
ax_a.set_ylim(0, 6.2)
ax_a.set_title("(a) Static pressure: stronger at Mach > 0.771", loc="left")

# (b) temperature against throttle setting ---------------------------------------
ax_b.axhline(0, color=GREY, lw=0.6)
ax_b.fill_between([20, TRA_THR], 0, T_LOW, color=LOW, lw=0)
ax_b.fill_between([TRA_THR, 90], 0, T_HIGH, color=HIGH, lw=0)
ax_b.text(37, T_LOW + 0.08, fmt(T_LOW), ha="center", va="bottom", fontsize=6.5)
ax_b.text(72, T_HIGH - 0.08, fmt(T_HIGH), ha="center", va="top", fontsize=6.5)
ax_b.axhline(avg_t, color=GREY, lw=0.9, ls=(0, (4, 2)))
ax_b.text(21, avg_t - 0.08, f"mean {fmt(avg_t)}", fontsize=6.5,
          color=GREY, ha="left", va="top")
ax_b.set_xticks([20, 30, 40, 54.4, 70, 80, 90], ["20", "30", "40", "54.4", "70", "80", "90"])
ax_b.set_xlim(20, 90)
ax_b.set_ylim(-2, 2)
ax_b.set_yticks([-2, -1, 0, 1, 2])
ax_b.set_xlabel("Throttle resolver angle (%)")
ax_b.set_ylabel("Sensitivity")
ax_b.set_title("(b) Temperature: the sign changes with power", loc="left")


# (c), (d) synthetic histories -------------------------------------------------
def history(ax, y, cyc, inside, T, tau, h, labels, ylim, ms):
    ax.axvspan(0, tau, color="#f2f2f2", lw=0)
    ax.text(tau / 2, ylim[0] + 0.15, "before onset", fontsize=6.5, color=GREY,
            ha="center", va="bottom")
    ax.scatter(cyc[inside], y[inside], s=ms, color=HIGH, alpha=0.25, lw=0, rasterized=True)
    ax.scatter(cyc[~inside], y[~inside], s=ms, color=LOW, alpha=0.25, lw=0, rasterized=True)
    ax.axhline(0, color=GREY, lw=0.6)
    t = np.arange(T)
    allp = np.ones_like(inside)
    ax.plot(t, ewma(y, cyc, inside, T, h), color=HIGH, lw=1.3, label=labels[0])
    ax.plot(t, ewma(y, cyc, ~inside, T, h), color=LOW, lw=1.3, label=labels[1])
    ax.plot(t, ewma(y, cyc, allp, T, h), color=INK, lw=1.7, label="All periods")
    ax.set_xlim(0, T)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Engine cycle")
    ax.set_ylabel("Residual (standard deviations)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              handlelength=1.6, columnspacing=1.0)


history(ax_c, y1, cyc1, in1, T1, tau1, 10, ("Mach > 0.771", "Mach \u2264 0.771"), (-3, 7), 3)
ax_c.set_title("(c) Static pressure: averaging dilutes the trend", loc="left")
history(ax_d, y2, cyc2, in2, T2, tau2, 5, ("Throttle > 54.4%", "Throttle \u2264 54.4%"),
        (-4, 4), 1.2)
ax_d.set_title("(d) Temperature trends partly cancel", loc="left")

fig.tight_layout(h_pad=3.2, w_pad=1.8, rect=(0, 0, 1, 0.965))
top = ax_a.get_position().y1
mid = (ax_a.get_position().y0 + ax_c.get_position().y1) / 2
fig.text(0.012, 0.995, "Sensitivities estimated on test engines", fontsize=8,
         fontweight="bold", color=GREY, va="top")
fig.text(0.012, ax_c.get_position().y1 + 0.052, "Illustrative degradation histories",
         fontsize=8, fontweight="bold", color=GREY, va="bottom")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("fig-dilution.pdf"))
out = parser.parse_args().output
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out)
plt.close(fig)
