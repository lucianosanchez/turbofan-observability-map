"""Checks for the scale of the internal validation and for the null simulation of the external test."""
from pathlib import Path
import numpy as np
import pytest
from opctx import study, observability as ob, residuals as res, robstudy
from opctx import calibration as cal
from opctx.data.observations import Unit


def engines():
    result = []
    for i in range(6):
        cycles = np.arange(100)
        x = np.linspace(-2, 2, 100) + .45 * i
        x = np.random.default_rng(i).permutation(x)
        y = np.maximum(cycles - 15, 0) / 85 * (1 + 4 * (x > 1.0))
        result.append(Unit(i, 100, cycles, x[:, None], y[:, None], None, 99 - cycles, 15))
    return result


@pytest.mark.parametrize("builder", ["latent", "direct"])
def test_correct_fold_scale(monkeypatch, builder):
    """Each omitted fold is standardized with the scale of the tree that assigns it."""
    us = engines()
    saved = ob.ObservabilityMap.groups
    calls = []

    def check(self, prepared, j):
        if len(prepared.Z) == 1:
            raw = prepared.Z[0] * self.op_std + self.op_mean
            assert any(np.allclose(raw, u.op) for u in us)
            calls.append(j)
        return saved(self, prepared, j)

    monkeypatch.setattr(ob.ObservabilityMap, "groups", check)
    ob.fit_map(us,
               res.healthy_model(us, 10),
               10,
               10,
               gate_alpha=.05,
               gate_folds=6,
               gate_perm=19,
               builder=builder)
    assert len(calls) == 6


def test_outer_scale(monkeypatch):
    """The same holds for the outer folds of the direct and corrected variants."""
    cfg = study.StudyConfig()
    cfg.observability.gate_perm = 5
    cfg.observability.n_perm = 9
    us = engines()
    expected = []
    for held in res.unit_folds(6, 6):
        inner = [u for i, u in enumerate(us) if i not in held]
        mu, sd = res.op_stats(inner)
        expected.append((us[held[0]].op - mu) / sd)
    calls = []

    def fit(cfg, name, units, variant):
        return ob.fit_map(units, res.healthy_model(units, 10), 10, 10, builder="direct")

    original = ob.ObservabilityMap.groups

    def track(self, P, j):
        calls.append(P.Z[0])
        return original(self, P, j)

    monkeypatch.setattr(robstudy, "map_variant", fit)
    monkeypatch.setattr(ob.ObservabilityMap, "groups", track)
    robstudy._crossfit_units(cfg, "DS01", us, "direct")
    np.testing.assert_allclose(calls, expected)


def test_batched_studentization():
    """The batched statistic of the null simulation equals the statistic of the study."""
    rng = np.random.default_rng(77)
    d, e, y, labels = [], [], [], []
    for n in (55, 67, 92, 42):
        d.append(np.maximum(np.arange(n) - 12, 0) / n)
        e.append(np.arange(n) < 9)
        y.append(rng.normal(size=(n, 6)))
        labels.append(rng.integers(0, 2, n))
    labels[0][:10] = 0
    P = ob.Prepared(y, d, [], e)
    groups = cal.label_draws(labels, 39, rng)
    novel = cal.stats(P, groups, y)
    for j in range(6):
        np.testing.assert_allclose(novel[:, j], ob._stats_from_labels(P, j, groups), rtol=1e-10)
        np.testing.assert_allclose(novel[0, j], ob.studentized(P, j, labels)[0], rtol=1e-10)


def test_protocol():
    """The configuration keeps the splits, seeds, permutations and criteria."""
    cfg = study.StudyConfig.load(Path(__file__).resolve().parents[1] / "configs/study.yaml")
    assert len(cfg.seeds) * len(cfg.all_subsets()) == 303
    assert len(robstudy.tasks(cfg)) == 57
    assert cfg.seeds == [0, 1, 2]
    assert cfg.observability.gate_perm == 199 and cfg.observability.n_perm == 999
    assert cfg.observability.power_min == 0.7 and cfg.robustness.power_min == 0.7
    assert cfg.calibration.replicates == 500 and cfg.calibration.rho == 0.6
