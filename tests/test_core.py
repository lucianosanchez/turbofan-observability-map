"""Data-free tests of the study pipeline."""

import numpy as np
import pandas as pd

from opctx import reference as REF
from opctx import residuals as RES
from opctx.data.observations import Unit, build_units


def _unit(T=60, n_obs=3, seed=0, informative=1, onset=30):
    rng = np.random.default_rng(seed)
    cyc = np.repeat(np.arange(T), n_obs)
    state = np.tile(np.arange(n_obs), T)
    op = np.column_stack([state + rng.normal(0, 0.05, len(cyc))])
    deg = np.clip(cyc - onset, 0, None) / 10.0
    sig = np.column_stack([10 * state + rng.normal(0, 0.1, len(cyc)) +
                           np.where(state == informative, deg, 0.0)])
    rul = (T - 1 - np.arange(T)).astype(float)
    return Unit(unit=seed, n_cycles=T, obs_cycle=cyc, op=op, sig=sig,
                known=state.astype(float), rul=rul, onset=onset)


def test_build_units_from_table():
    df = pd.DataFrame({"unit": [1] * 6, "cycle": [1, 1, 2, 2, 3, 3], "obs": [0, 1] * 3,
                       "a": np.arange(6.), "s": np.arange(6.), "RUL": [2, 2, 1, 1, 0, 0],
                       "hs": [1, 1, 1, 1, 0, 0]})
    u = build_units(df, ["a"], ["s"])[0]
    assert u.n_cycles == 3 and list(u.obs_cycle) == [0, 0, 1, 1, 2, 2]
    assert list(u.rul) == [2, 1, 0] and u.onset == 2


def test_power_level_sampling(tmp_path):
    h5py = __import__("pytest").importorskip("h5py")
    from opctx.data import ncmapss
    rng = np.random.default_rng(0)
    W, X, A, Y = [], [], [], []
    for c in range(1, 4):
        n = 50 + 7 * c
        W.append(np.c_[rng.uniform(0, 3e4, n), rng.uniform(.2, .8, n),
                       np.round(rng.uniform(20, 90, n) / 5) * 5, rng.uniform(450, 520, n)])
        X.append(rng.normal(size=(n, 14)))
        A.append(np.c_[np.ones(n), np.full(n, c), np.ones(n), np.ones(n)])
        Y.append(np.full((n, 1), 10.0 - c))
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f["W_dev"], f["X_s_dev"] = np.vstack(W), np.vstack(X)
        f["A_dev"], f["Y_dev"] = np.vstack(A), np.vstack(Y)
    df = pd.read_csv(ncmapss.preprocess_h5(tmp_path / "x.h5", tmp_path / "o.csv",
                                           n_obs=4, order_by="TRA"))
    for c, w in enumerate(W, start=1):
        o = np.argsort(w[:, 2], kind="stable")
        seg = np.minimum(np.arange(len(o)) * 4 // len(o), 3)
        ref = np.array([w[o[seg == s], 2].mean() for s in range(4)])
        got = df[df["cycle"] == c].sort_values("obs")["TRA"].to_numpy()
        assert np.allclose(got, ref)
        assert np.all(np.diff(got) >= 0)

def test_drift_is_causal():
    u = _unit(T=40, seed=1)
    r = u.sig.copy()
    F, _, _ = RES.drift(u, r, np.ones(len(r)), 10, 0.5 ** (1 / 5.0))
    r2 = r.copy()
    r2[u.obs_cycle >= 25] += 100.0                  # change the future only
    F2, _, _ = RES.drift(u, r2, np.ones(len(r)), 10, 0.5 ** (1 / 5.0))
    assert np.allclose(F[:25], F2[:25]) and not np.allclose(F[25:], F2[25:])


def test_degradation_level():
    u = _unit(T=60, onset=30)
    D = RES.degradation_level(u)
    assert D[u.obs_cycle < 30].max() == 0 and np.isclose(D.max(), 29 / 30)


def test_reference_models():
    units = [_unit(T=50 + 12 * s, seed=s, onset=20 + 12 * s) for s in range(8)]
    folds = RES.unit_folds(len(units), 4)
    hm = RES.healthy_model(units, 10)
    clock = REF.fit_model("clock", units, folds, 10, 5.0, 1.0, use_signals=False)
    norm = REF.fit_model("normalized", units, folds, 10, 5.0, 1.0, use_signals=True, healthy=hm)
    assert clock.cols == [0, 1] and len(norm.w) == 2 + units[0].sig.shape[1]
    p = norm.predict(units[:2], 10, 5.0)
    assert len(p[1]) == units[1].n_cycles and (p[0] >= 0).all()
    assert len(norm.oof) == len(units) and np.isfinite(norm.cv_error)
    # the drift of the residuals carries information about the remaining life
    assert norm.cv_error < clock.cv_error


def test_controlled_signals():
    from opctx.data import controlled
    assert controlled.parse("DS03~b2~s0.5") == ("DS03", 2.0, 0.5)
    rng = np.random.default_rng(0)
    units = []
    for i in range(6):
        T, n = 80, 10
        cyc = np.repeat(np.arange(T), n)
        op = np.column_stack([rng.uniform(0, 1, T * n), rng.uniform(0, 1, T * n),
                              rng.uniform(20, 90, T * n), rng.uniform(450, 520, T * n)])
        units.append(Unit(unit=i, n_cycles=T, obs_cycle=cyc, op=op, sig=np.zeros((T * n, 1)),
                          known=np.zeros(T * n), rul=np.arange(T)[::-1].astype(float), onset=30))
    syn = controlled.synthesize(units, ["alt", "Mach", "TRA", "T2"], 3.0, 2.0, 2, seed=1)
    assert all(s.sig.shape == (u.sig.shape[0], 2) for s, u in zip(syn, units))
    assert all(np.array_equal(s.op, u.op) for s, u in zip(syn, units))


# ---------------------------------------------------------------------------
# Observability map
# ---------------------------------------------------------------------------

def _obs_toy(n_units=8, slope_hi=3.0, slope_lo=3.0, seed=0):
    """Prepared data for one signal: context z in {low, high}, deviation
    slope_g * D + noise, unit baselines."""
    from opctx import observability as OB
    rng = np.random.default_rng(seed)
    P = OB.Prepared([], [], [], [])
    for u in range(n_units):
        n = 300
        t = np.repeat(np.arange(100), 3)
        D = np.clip((t - 30) / 70.0, 0, None)
        z = rng.normal(size=(n, 1))
        s = np.where(z[:, 0] > 0.5, slope_hi, slope_lo)
        y = rng.normal() + s * D + rng.normal(size=n)
        P.r.append(y[:, None]); P.D.append(D); P.Z.append(z); P.early.append(t < 10)
    return P


def test_fast_permutation_matches_direct():
    from opctx import observability as OB
    P = _obs_toy(slope_hi=4.0, slope_lo=1.0)
    g = [(z[:, 0] > 0.5).astype(int) for z in P.Z]
    k = 4
    Tf = OB._perm_stats(P, 0, g, k, np.random.default_rng(3))
    rng = np.random.default_rng(3)
    perms = [[rng.permutation(x) for _ in range(k)] for x in g]
    Ts = [OB.studentized(P, 0, [perms[u][i] for u in range(len(g))])[0] for i in range(k)]
    assert np.allclose(Tf, Ts)


def test_permutation_test_level_and_power():
    from opctx import observability as OB
    pn = []
    for sd in range(20):
        P = _obs_toy(slope_hi=2.0, slope_lo=2.0, seed=sd)
        g = [(z[:, 0] > 0.5).astype(int) for z in P.Z]
        pn.append(OB.permutation_test(P, 0, g, 2, 199, np.random.default_rng(sd))["p"])
    assert np.mean(np.array(pn) < 0.05) <= 0.2          # level (20 replicates)
    P = _obs_toy(slope_hi=4.0, slope_lo=1.0, seed=99)
    g = [(z[:, 0] > 0.5).astype(int) for z in P.Z]
    assert OB.permutation_test(P, 0, g, 2, 199, np.random.default_rng(0))["p"] < 0.01


def test_signal_rule_recovers_region():
    from opctx import observability as OB
    P = _obs_toy(n_units=10, slope_hi=5.0, slope_lo=0.5, seed=4)
    rule = OB.fit_signal_rule(P, 0, depth=1)
    assert rule.tree is not None
    thr = rule.tree.tree_.threshold[0]
    assert abs(thr - 0.5) < 0.3
    assert rule.s.max() > 3 * abs(rule.s.min())


def test_rotation_keeps_within_cycle_position():
    from opctx import observability as OB
    cyc = np.repeat(np.arange(5), 3)
    g = np.tile([0, 1, 1], 5)
    R = OB._rotations(g, cyc, 7, np.random.default_rng(0))
    assert R.shape == (7, 15)
    assert (R == g).all()


def test_direct_tree_recovers_region():
    from opctx import observability as OB
    P = _obs_toy(n_units=10, slope_hi=5.0, slope_lo=0.5, seed=4)
    rule = OB.fit_signal_rule_direct(P, 0, depth=1)
    assert rule.tree is not None
    assert abs(rule.tree.tree_.threshold[0] - 0.5) < 0.3
    assert rule.s.max() > 3 * abs(rule.s.min())
