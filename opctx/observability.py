"""Observability of degradation by signal and operating context.

For every monitored signal j, the training periods are assigned to latent
classes by their degradation response (classification EM for a mixture of
regressions through the origin of the deviation on the degradation level).
A shallow decision tree on the operating context is then fitted, a posteriori,
to synthesize the class from what is observable: its leaves, merged into the
predicted classes, are the readable rule ("in this region of the flight
envelope signal j responds to degradation with sensitivity a; elsewhere, b").

The rule is evaluated on units that were not used to build it, with a
studentized statistic for the difference between the group sensitivities,
calibrated by permuting the group labels among the periods of each unit.

The optional drift weights each deviation by its signed training slope
divided by its early variance. The minimum-variance result assumes a common
degradation level, known sensitivities and conditionally uncorrelated errors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from . import residuals as RES
from .residuals import degradation_level


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------

@dataclass
class Prepared:
    r: List[np.ndarray]        # residuals of the healthy-engine model, scaled (n_obs, p)
    D: List[np.ndarray]        # degradation level per period (training: from RUL/onset)
    Z: List[np.ndarray]        # standardized operating context (n_obs, p_o)
    early: List[np.ndarray]    # periods in the baseline window
    cyc: List[np.ndarray] = field(default_factory=list)   # cycle of each period


def prepare(units, healthy, sig_scale, op_mean, op_std, baseline_cycles, with_D=True):
    res = RES.residual_units(units, healthy)
    r = [x.sig / sig_scale for x in res]
    Z = [(u.op - op_mean) / op_std for u in units]
    D = [degradation_level(u) if with_D else None for u in units]
    early = [u.obs_cycle < baseline_cycles for u in units]
    return Prepared(r, D, Z, early, [u.obs_cycle.copy() for u in units])


def group_baselines(r, early, g, K):
    """Per-unit baseline of each group: mean of the early periods of that
    group; the unit's overall early mean when the group has fewer than two."""
    p = r.shape[1]
    base_all = r[early].mean(0) if early.sum() >= 2 else np.zeros(p)
    B = np.tile(base_all, (K, 1))
    for k in range(K):
        m = early & (g == k)
        if m.sum() >= 2:
            B[k] = r[m].mean(0)
    return B[g]


# ---------------------------------------------------------------------------
# Latent classes for one signal and post-hoc encoder
# ---------------------------------------------------------------------------

def latent_classes_signal(y, D, K=2, n_iter=50):
    """Classification EM for y_i = s_k D_i + e_i (through the origin), 1-D."""
    ratio = y / np.maximum(D, 1e-9)
    z = np.digitize(ratio, np.quantile(ratio, np.linspace(0, 1, K + 1)[1:-1]))
    for _ in range(n_iter):
        s = np.array([(D[z == k] * y[z == k]).sum() / max((D[z == k] ** 2).sum(), 1e-9)
                      for k in range(K)])
        z_new = ((y[:, None] - D[:, None] * s[None]) ** 2).argmin(1)
        if np.array_equal(z_new, z):
            break
        z = z_new
    return z, s


def ls_slope(y, D):
    return float((D * y).sum() / max((D ** 2).sum(), 1e-12))


def group_slopes(P: Prepared, j, groups, K, d_min=0.0):
    """Least-squares sensitivity of signal j in each group, with per-(unit,
    group) baselines, and the cluster-robust (by unit) variance of each slope."""
    num = np.zeros(K); den = np.zeros(K)
    per_unit = []
    for r, D, e, g in zip(P.r, P.D, P.early, groups):
        y = r[:, j] - group_baselines(r[:, [j]], e, g, K)[:, 0]
        m = D > d_min
        per_unit.append((y[m], D[m], g[m]))
        for k in range(K):
            mk = g[m] == k
            num[k] += (D[m][mk] * y[m][mk]).sum(); den[k] += (D[m][mk] ** 2).sum()
    s = num / np.maximum(den, 1e-12)
    # cluster-robust variance: sum over units of (sum_i D_i e_i)^2 / den^2
    meat = np.zeros(K)
    for y, D, g in per_unit:
        for k in range(K):
            mk = g == k
            meat[k] += ((D[mk] * (y[mk] - s[k] * D[mk])).sum()) ** 2
    var = meat / np.maximum(den, 1e-12) ** 2
    return s, var, den


@dataclass
class SignalRule:
    j: int
    tree: object                     # DecisionTreeClassifier on the context (or None)
    K: int
    s: np.ndarray                    # group sensitivities (training)
    var: np.ndarray
    freq: np.ndarray
    agreement: float                 # encoder vs latent classes (training periods)
    latent_s: np.ndarray
    leaf_group: dict = field(default_factory=dict)   # leaf id -> group
    hi: int = 1                      # latent class with the larger |sensitivity|
    share: float = 0.5               # share of that class among training periods
    noise: np.ndarray = None         # noise variance of each group (early periods)

    def groups(self, Z):
        if self.tree is None:
            return np.zeros(len(Z), dtype=int)
        leaf = self.tree.apply(Z)
        return np.array([self.leaf_group[int(l)] for l in leaf], dtype=int)


def fit_signal_rule(P: Prepared, j, K=2, depth=2, d_min=0.1, min_leaf_frac=0.05, seed=0):
    """Latent classes of the degraded training periods of signal j, and a
    shallow tree on the context fitted to them a posteriori. Each leaf goes to
    group 1 if its share of the latent class with the larger |sensitivity|
    exceeds the overall share (lift > 1), and to group 0 otherwise."""
    from sklearn.tree import DecisionTreeClassifier
    ys, Ds, Zs = [], [], []
    for r, D, Z, e in zip(P.r, P.D, P.Z, P.early):
        b = r[e, j].mean() if e.sum() >= 2 else 0.0
        m = D >= d_min
        ys.append(r[m, j] - b); Ds.append(D[m]); Zs.append(Z[m])
    y = np.concatenate(ys); D = np.concatenate(Ds); Zt = np.vstack(Zs)
    z, s_lat = latent_classes_signal(y, D, K)
    hi = int(np.argmax(np.abs(s_lat)))
    share = float(np.mean(z == hi))
    rule = SignalRule(j=j, tree=None, K=K, s=np.zeros(K), var=np.zeros(K), freq=np.zeros(K),
                      agreement=1.0, latent_s=s_lat, hi=hi, share=share)
    if 0 < share < 1:
        tree = DecisionTreeClassifier(max_depth=depth,
                                      min_samples_leaf=max(20, int(min_leaf_frac * len(z))),
                                      random_state=seed).fit(Zt, (z == hi).astype(int))
        leaves = np.unique(tree.apply(Zt))
        pos = list(tree.classes_).index(1) if 1 in tree.classes_ else None
        lg = {}
        for lf in leaves:
            pi = tree.tree_.value[lf][0]
            pi = pi / pi.sum()
            lg[int(lf)] = int(pos is not None and pi[pos] > share)
        if len(set(lg.values())) == 2:
            rule.tree, rule.leaf_group = tree, lg
            g_tr = rule.groups(Zt)
            rule.agreement = float(np.mean(g_tr == (z == hi)))
    groups = [rule.groups(Z) for Z in P.Z]
    rule.s, rule.var, _ = group_slopes(P, j, groups, K)
    allg = np.concatenate(groups)
    rule.freq = np.array([(allg == k).mean() for k in range(K)])
    rule.noise = group_noise(P, j, groups, K)
    return rule


def fit_signal_rule_direct(P: Prepared, j, K=2, depth=2, d_min=0.1, min_leaf_frac=0.05, seed=0):
    """Comparison: a varying-coefficient tree fitted directly, without latent
    classes. A regression tree on the context of the ratio y/D with weights D^2
    chooses, at every split, the partition that best fits leaf-specific slopes
    through the origin (sum_i D_i^2 (y_i/D_i - s)^2 = sum_i (y_i - s D_i)^2), the
    criterion of model-based recursive partitioning for this regression. Each
    leaf goes to group 1 if its slope exceeds the pooled slope in the direction
    of the pooled response (signed comparison)."""
    from sklearn.tree import DecisionTreeRegressor
    ys, Ds, Zs = [], [], []
    for r, D, Z, e in zip(P.r, P.D, P.Z, P.early):
        b = r[e, j].mean() if e.sum() >= 2 else 0.0
        m = D >= d_min
        ys.append(r[m, j] - b); Ds.append(D[m]); Zs.append(Z[m])
    y = np.concatenate(ys); D = np.concatenate(Ds); Zt = np.vstack(Zs)
    s0 = ls_slope(y, D)
    tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=max(20, int(min_leaf_frac * len(y))),
                                 random_state=seed).fit(Zt, y / D, sample_weight=D ** 2)
    leaves = np.unique(tree.apply(Zt))
    sg = 1.0 if s0 >= 0 else -1.0
    lg = {int(lf): int(sg * (tree.tree_.value[lf][0][0] - s0) > 0) for lf in leaves}
    rule = SignalRule(j=j, tree=None, K=K, s=np.zeros(K), var=np.zeros(K), freq=np.zeros(K),
                      agreement=float("nan"), latent_s=np.array([s0, s0]))
    if len(set(lg.values())) == 2:
        rule.tree, rule.leaf_group = tree, lg
    groups = [rule.groups(Z) for Z in P.Z]
    rule.s, rule.var, _ = group_slopes(P, j, groups, K)
    allg = np.concatenate(groups)
    rule.freq = np.array([(allg == k).mean() for k in range(K)])
    rule.noise = group_noise(P, j, groups, K)
    return rule


def group_noise(P: Prepared, j, groups, K):
    """Variance of signal j about its per-(unit, group) baseline in the early
    periods, by group (pooled over groups when a group has too few)."""
    res = [[] for _ in range(K)]
    for r, e, g in zip(P.r, P.early, groups):
        y = r[:, j] - group_baselines(r[:, [j]], e, g, K)[:, 0]
        for k in range(K):
            res[k].append(y[e & (g == k)])
    allr = np.concatenate([np.concatenate(x) for x in res])
    v_all = float(allr.var()) if allr.size > 2 else 1.0
    out = []
    for k in range(K):
        x = np.concatenate(res[k])
        out.append(float(x.var()) if x.size >= 10 else v_all)
    return np.maximum(np.array(out), 1e-6)


# ---------------------------------------------------------------------------
# Validation: studentized difference, permutation within units
# ---------------------------------------------------------------------------

def studentized(P: Prepared, j, groups, K=2, d_min=0.0):
    s, var, den = group_slopes(P, j, groups, K, d_min)
    if K != 2 or (den <= 0).any():
        return 0.0, s
    return float((s[1] - s[0]) ** 2 / max(var[0] + var[1], 1e-12)), s


def permutation_test(P: Prepared, j, groups, K=2, n_perm=999, rng=None, d_min=0.0,
                     scheme="period"):
    """Studentized statistic for the difference between the two group
    sensitivities of signal j on the evaluation units, and its Monte Carlo
    p-value. With ``scheme="period"`` the group labels are permuted among the
    periods of each unit; with ``scheme="rotation"`` the sequence of labels of
    each unit is shifted cyclically by a random number of whole cycles, which
    keeps the serial dependence of the labels and of the residuals. The labels
    of the early, baseline periods move with the rest, so the per-group
    baselines are recomputed for every draw."""
    rng = rng or np.random.default_rng(0)
    T, s = studentized(P, j, groups, K, d_min)
    if not np.isfinite(T) or all(len(np.unique(g)) < 2 for g in groups):
        return {"T": float("nan"), "p": float("nan"), "s": s.tolist()}
    if scheme == "rotation":
        Gs = [_rotations(g, c, n_perm, rng) for g, c in zip(groups, P.cyc)]
    else:
        Gs = [np.array([rng.permutation(g) for _ in range(n_perm)]) for g in groups]
    Tp = _stats_from_labels(P, j, Gs, d_min)
    return {"T": T, "p": float((1 + np.sum(Tp >= T)) / (n_perm + 1)), "s": s.tolist()}


def _rotations(g, cyc, n_perm, rng):
    """n_perm cyclic shifts, by whole cycles, of the label sequence of a unit.
    The period with position w within cycle c takes the label of the period with
    position w within cycle c + k (cyclically); when cycles have different
    numbers of periods, the label sequence is shifted period by period by the
    number of periods of k cycles."""
    cycles, inv, counts = np.unique(cyc, return_inverse=True, return_counts=True)
    nc = len(cycles)
    if nc < 2:
        return np.tile(g, (n_perm, 1))
    ks = rng.integers(1, nc, n_perm)
    if np.all(counts == counts[0]):
        m = counts[0]
        order = np.lexsort((np.arange(len(g)), inv))          # periods sorted by cycle
        L = g[order].reshape(nc, m)
        out = np.empty((n_perm, len(g)), dtype=g.dtype)
        for r, k in enumerate(ks):
            out[r, order] = np.roll(L, -k, axis=0).ravel()
        return out
    per = len(g) / nc
    return np.array([np.roll(g, -int(round(k * per))) for k in ks])


def _perm_stats(P: Prepared, j, groups, n_perm, rng, d_min=0.0):
    Gs = [np.array([rng.permutation(g) for _ in range(n_perm)]) for g in groups]
    return _stats_from_labels(P, j, Gs, d_min)


def _stats_from_labels(P: Prepared, j, Gs, d_min=0.0):
    """Vectorized studentized statistics for given label draws (one
    (n_draws, n_periods) array per unit)."""
    n_perm = Gs[0].shape[0]
    num = np.zeros((n_perm, 2)); den = np.zeros((n_perm, 2))
    stats = []
    for r, D, e, G in zip(P.r, P.D, P.early, Gs):
        y = r[:, j]
        G1 = (G == 1).astype(float); G0 = 1.0 - G1
        E = e[None, :].astype(float)
        c1 = (G1 * E).sum(1); c0 = (G0 * E).sum(1)
        ball = y[e].mean() if e.sum() >= 2 else 0.0
        b1 = np.where(c1 >= 2, (G1 * E * y).sum(1) / np.maximum(c1, 1), ball)
        b0 = np.where(c0 >= 2, (G0 * E * y).sum(1) / np.maximum(c0, 1), ball)
        m = (D > d_min).astype(float)[None, :]
        Dm = D[None, :] * m
        Y = y[None, :] - (G1 * b1[:, None] + G0 * b0[:, None])
        stats.append((G1, G0, Y, Dm))
        num[:, 1] += (G1 * Dm * Y).sum(1); den[:, 1] += (G1 * Dm ** 2).sum(1)
        num[:, 0] += (G0 * Dm * Y).sum(1); den[:, 0] += (G0 * Dm ** 2).sum(1)
    s = num / np.maximum(den, 1e-12)
    meat = np.zeros((n_perm, 2))
    for G1, G0, Y, Dm in stats:
        meat[:, 1] += ((G1 * Dm * (Y - s[:, [1]] * Dm)).sum(1)) ** 2
        meat[:, 0] += ((G0 * Dm * (Y - s[:, [0]] * Dm)).sum(1)) ** 2
    var = meat / np.maximum(den, 1e-12) ** 2
    T = (s[:, 1] - s[:, 0]) ** 2 / np.maximum(var[:, 0] + var[:, 1], 1e-12)
    T[(den <= 0).any(1)] = 0.0
    return T


def explained_fraction(P: Prepared, j, groups, K=2, d_min=0.3):
    """Fraction of the squared deviation of degraded periods that group-specific
    sensitivities explain beyond a common one (same per-(unit, group) baselines)."""
    s, _, _ = group_slopes(P, j, groups, K)
    num0 = den0 = 0.0
    ys, Ds, gs = [], [], []
    for r, D, e, g in zip(P.r, P.D, P.early, groups):
        y = r[:, j] - group_baselines(r[:, [j]], e, g, K)[:, 0]
        m = D > d_min
        ys.append(y[m]); Ds.append(D[m]); gs.append(g[m])
    y = np.concatenate(ys); D = np.concatenate(Ds); g = np.concatenate(gs)
    s0 = ls_slope(y, D)
    e0 = ((y - s0 * D) ** 2).sum(); e1 = ((y - s[g] * D) ** 2).sum()
    return float(1 - e1 / max(e0, 1e-12))


# ---------------------------------------------------------------------------
# Observability map: all signals
# ---------------------------------------------------------------------------

@dataclass
class ObservabilityMap:
    healthy: tuple
    sig_scale: np.ndarray
    op_mean: np.ndarray
    op_std: np.ndarray
    baseline_cycles: int
    rules: List[SignalRule] = field(default_factory=list)
    gate: Optional[list] = None
    builder: str = "latent"
    scheme: str = "period"

    def prepare(self, units, with_D=True):
        return prepare(units, self.healthy, self.sig_scale, self.op_mean, self.op_std,
                       self.baseline_cycles, with_D)

    def groups(self, P: Prepared, j):
        return [self.rules[j].groups(Z) for Z in P.Z]


def fit_map(units, healthy, healthy_cycles, baseline_cycles, K=2, depth=2, d_min=0.1, seed=0,
            gate_alpha=None, gate_folds=6, gate_perm=199, builder="latent", scheme="period",
            transform=None):
    """Map of every signal. With ``gate_alpha``, the rule of a signal is kept
    only if it passes a cross-fitted permutation test on the training units
    themselves (each unit grouped by the rule learned without it) at that
    level; otherwise the signal gets a single group (its ordinary drift)."""
    res = RES.residual_units(units, healthy)
    early = np.vstack([x.sig[x.obs_cycle < healthy_cycles] for x in res])
    sig_scale = np.where(early.std(0) > 1e-12, early.std(0), 1.0)
    op_mean, op_std = RES.op_stats(units)
    M = ObservabilityMap(healthy, sig_scale, op_mean, op_std, baseline_cycles)
    M.builder, M.scheme = builder, scheme
    P = M.prepare(units)
    if transform is not None:
        P = transform(P)
    fit_rule = fit_signal_rule if builder == "latent" else fit_signal_rule_direct
    M.rules = [fit_rule(P, j, K, depth, d_min, seed=seed) for j in range(len(sig_scale))]
    M.gate = None
    if gate_alpha is not None and len(units) >= 2:
        folds = RES.unit_folds(len(units), gate_folds)
        G = [[None] * len(units) for _ in M.rules]
        for held in folds:
            inner = [u for i, u in enumerate(units) if i not in set(held)]
            Mi, _ = fit_map(inner, healthy, healthy_cycles, baseline_cycles, K, depth, d_min, seed,
                            builder=builder, transform=transform)
            Ph = Mi.prepare([units[i] for i in held])
            if transform is not None:
                Ph = transform(Ph)
            for j in range(len(M.rules)):
                for i, g in zip(held, Mi.groups(Ph, j)):
                    G[j][i] = g
        rng = np.random.default_rng(seed + 7)
        M.gate = []
        for j, rule in enumerate(M.rules):
            p = float("nan")
            if rule.tree is not None and not all(len(np.unique(g)) < 2 for g in G[j]):
                p = permutation_test(P, j, G[j], K, gate_perm, rng, scheme=scheme)["p"]
            M.gate.append(p)
            if not (np.isfinite(p) and p < gate_alpha):
                single_group(P, rule)
    return M, P


def single_group(P: Prepared, rule: SignalRule):
    """Replace the rule of a signal by a single group."""
    rule.tree = None
    groups = [np.zeros(len(Z), dtype=int) for Z in P.Z]
    s, var, _ = group_slopes(P, rule.j, groups, rule.K)
    rule.s = np.array([s[0]] * rule.K); rule.var = np.array([var[0]] * rule.K)
    rule.freq = np.array([1.0] + [0.0] * (rule.K - 1))
    rule.noise = group_noise(P, rule.j, groups, rule.K)


def validate_map(M: ObservabilityMap, units, n_perm=999, seed=0, scheme="period",
                 transform=None, D_power=1.0):
    P = M.prepare(units)
    if transform is not None:
        P = transform(P)
    if D_power != 1.0:
        P = Prepared(P.r, [d ** D_power for d in P.D], P.Z, P.early, P.cyc)
    rng = np.random.default_rng(seed)
    out = []
    for j, rule in enumerate(M.rules):
        g = M.groups(P, j)
        if rule.tree is None:
            out.append({"j": j, "rule": False})
            continue
        t = permutation_test(P, j, g, rule.K, n_perm, rng, scheme=scheme)
        t.update({"j": j, "rule": True, "explained": explained_fraction(P, j, g, rule.K),
                  "s_train": rule.s.tolist(),
                  "freq_eval": [float(np.mean(np.concatenate(g) == k)) for k in range(rule.K)]})
        out.append(t)
    return out


# ---------------------------------------------------------------------------
# Readable rules
# ---------------------------------------------------------------------------

def _leaf_boxes(rule: SignalRule, op_mean, op_std, p_o):
    """Leaves of the encoder as boxes in physical units: (lo, hi) per variable."""
    t = rule.tree.tree_
    out = []

    def walk(node, box):
        if t.children_left[node] == -1:
            out.append((box, rule.leaf_group[int(node)]))
            return
        f = t.feature[node]
        x = t.threshold[node] * op_std[f] + op_mean[f]
        lo, hi = box[f]
        left = dict(box); left[f] = (lo, min(hi, x))
        right = dict(box); right[f] = (max(lo, x), hi)
        walk(t.children_left[node], left)
        walk(t.children_right[node], right)

    walk(0, {f: (-np.inf, np.inf) for f in range(p_o)})
    return out


def _merge_boxes(boxes):
    """Merge boxes of the same group that differ in one variable only and are
    adjacent there (the result of a split whose two children share the group)."""
    boxes = [dict(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for a in range(len(boxes)):
            for b in range(a + 1, len(boxes)):
                A, B = boxes[a], boxes[b]
                diff = [f for f in A if A[f] != B[f]]
                if len(diff) == 1:
                    f = diff[0]
                    (la, ha), (lb, hb) = A[f], B[f]
                    if np.isclose(ha, lb) or np.isclose(hb, la):
                        A[f] = (min(la, lb), max(ha, hb))
                        boxes.pop(b); changed = True
                        break
                elif not diff:
                    boxes.pop(b); changed = True
                    break
            if changed:
                break
    return boxes


def _box_text(box, op_vars):
    parts = []
    for f, (lo, hi) in box.items():
        if np.isfinite(lo) and np.isfinite(hi):
            parts.append(f"{lo:.3g} < {op_vars[f]} <= {hi:.3g}")
        elif np.isfinite(lo):
            parts.append(f"{op_vars[f]} > {lo:.3g}")
        elif np.isfinite(hi):
            parts.append(f"{op_vars[f]} <= {hi:.3g}")
    return " and ".join(parts) or "always"


def group_boxes(M: ObservabilityMap, j):
    rule = M.rules[j]
    if rule.tree is None:
        return {0: [{}]}
    p_o = len(M.op_mean)
    lb = _leaf_boxes(rule, M.op_mean, M.op_std, p_o)
    return {k: _merge_boxes([b for b, g in lb if g == k]) for k in range(rule.K)}


def rule_lines(M: ObservabilityMap, j, op_vars, sig_name=None):
    """Readable rule of signal j: for each group, its sensitivity, its share of
    the training periods, and the region of the operating context (in physical
    units) where it applies."""
    rule = M.rules[j]
    name = sig_name or f"signal {j}"
    if rule.tree is None:
        return [f"{name}: a single group, sensitivity {rule.s[0]:+.2f}"]
    out = [f"{name}:"]
    for k, boxes in group_boxes(M, j).items():
        region = " or ".join(f"({_box_text(b, op_vars)})" for b in boxes)
        out.append(f"  sensitivity {rule.s[k]:+.2f} ({rule.freq[k]:.0%} of periods) if {region}")
    return out


def contrastive(M: ObservabilityMap, P: Prepared, j, d_min=0.1):
    """Precision, coverage and lift of each leaf of the encoder of signal j with
    respect to the latent class with the larger |sensitivity| (training periods
    with D >= d_min)."""
    rule = M.rules[j]
    if rule.tree is None:
        return []
    ys, Ds, Zs = [], [], []
    for r, D, Z, e in zip(P.r, P.D, P.Z, P.early):
        b = r[e, j].mean() if e.sum() >= 2 else 0.0
        m = D >= d_min
        ys.append(r[m, j] - b); Ds.append(D[m]); Zs.append(Z[m])
    y = np.concatenate(ys); D = np.concatenate(Ds); Z = np.vstack(Zs)
    z, _ = latent_classes_signal(y, D, rule.K)
    hit = z == rule.hi
    leaf = rule.tree.apply(Z)
    rows = []
    for lf in np.unique(leaf):
        m = leaf == lf
        prec = float(np.mean(hit[m]))
        rows.append({"leaf": int(lf), "group": rule.leaf_group[int(lf)], "precision": prec,
                     "coverage": float(np.sum(hit & m) / max(hit.sum(), 1)),
                     "lift": prec / max(rule.share, 1e-12), "support": int(m.sum())})
    return rows


# ---------------------------------------------------------------------------
# Degradation estimate weighted by observability
# ---------------------------------------------------------------------------

def weighted_drift(M: ObservabilityMap, units, rho, P: Optional[Prepared] = None):
    """For every unit and cycle and every signal j, the exponentially weighted
    mean of the deviations of its periods, each weighted by the relative
    sensitivity of the period's group over its noise variance, s_g / sigma_g^2,
    scaled to unit mean (per-(unit, group) baselines). These are the weights of
    the minimum-variance linear estimate of the degradation level. For a signal
    whose rule has a single group it equals the ordinary drift."""
    from scipy.signal import lfilter
    P = P or M.prepare(units, with_D=False)
    out = []
    for n, u in enumerate(units):
        r, e, Z = P.r[n], P.early[n], P.Z[n]
        p = r.shape[1]
        T = u.n_cycles
        num = np.zeros((T, p)); den = np.zeros(T)
        np.add.at(den, u.obs_cycle, 1.0)
        for j, rule in enumerate(M.rules):
            g = rule.groups(Z)
            y = r[:, j] - group_baselines(r[:, [j]], e, g, rule.K)[:, 0]
            if rule.tree is None:
                w = np.ones(len(g))
            else:
                # minimum-variance weights s_g / sigma_g^2, scaled to unit mean
                wg = rule.s / rule.noise
                wbar = float((rule.freq * np.abs(wg)).sum())
                w = wg[g] / wbar if wbar > 1e-12 else np.ones(len(g))
            np.add.at(num[:, j], u.obs_cycle, w * y)
        A = lfilter([1.0], [1.0, -rho], num, axis=0)
        B = lfilter([1.0], [1.0, -rho], den)
        out.append(np.where(B[:, None] > 1e-12, A / np.maximum(B[:, None], 1e-12), 0.0))
    return out


# ---------------------------------------------------------------------------
# Rules fitted and validated on prepared data (semi-synthetic experiments)
# ---------------------------------------------------------------------------

def subset_P(P: Prepared, idx):
    idx = list(idx)
    return Prepared([P.r[i] for i in idx], [P.D[i] for i in idx], [P.Z[i] for i in idx],
                    [P.early[i] for i in idx], [P.cyc[i] for i in idx])


def fit_rules_P(P: Prepared, K=2, depth=2, d_min=0.1, seed=0, gate_alpha=None, gate_folds=6,
                gate_perm=199, builder="latent", scheme="period"):
    """Same rules as fit_map, from prepared residuals (one list entry per unit)."""
    fit_rule = fit_signal_rule if builder == "latent" else fit_signal_rule_direct
    p = P.r[0].shape[1]
    rules = [fit_rule(P, j, K, depth, d_min, seed=seed) for j in range(p)]
    gate = None
    n = len(P.r)
    if gate_alpha is not None and n >= 2:
        folds = RES.unit_folds(n, gate_folds)
        G = [[None] * n for _ in rules]
        for held in folds:
            inner = subset_P(P, [i for i in range(n) if i not in set(held)])
            ri = [fit_rule(inner, j, K, depth, d_min, seed=seed) for j in range(p)]
            for j in range(p):
                for i in held:
                    G[j][i] = ri[j].groups(P.Z[i])
        rng = np.random.default_rng(seed + 7)
        gate = []
        for j, rule in enumerate(rules):
            pv = float("nan")
            if rule.tree is not None and not all(len(np.unique(g)) < 2 for g in G[j]):
                pv = permutation_test(P, j, G[j], K, gate_perm, rng, scheme=scheme)["p"]
            gate.append(pv)
            if not (np.isfinite(pv) and pv < gate_alpha):
                single_group(P, rule)
    return rules, gate


def validate_P(rules, P: Prepared, n_perm=999, seed=0, scheme="period"):
    rng = np.random.default_rng(seed)
    out = []
    for j, rule in enumerate(rules):
        g = [rule.groups(Z) for Z in P.Z]
        if rule.tree is None:
            out.append({"j": j, "rule": False})
            continue
        t = permutation_test(P, j, g, rule.K, n_perm, rng, scheme=scheme)
        t.update({"j": j, "rule": True, "explained": explained_fraction(P, j, g, rule.K),
                  "s_train": rule.s.tolist()})
        out.append(t)
    return out
