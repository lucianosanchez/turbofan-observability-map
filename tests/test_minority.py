"""Illustration from the manuscript. This checks the estimator before screening."""
import numpy as np
from opctx.observability import Prepared, fit_signal_rule


def test_same_majority_opposite_response():
    # Two equal-sized settings, each with a zero baseline and a common D.
    setting = np.r_[0, 0, 1, 1, np.zeros(100), np.ones(100)][:, None]
    d = np.r_[np.zeros(4), np.full(200, 0.5)]
    slopes = np.r_[np.zeros(4), [-3.] * 10, [1.] * 90, [-3.] * 40, [1.] * 60]
    data = Prepared([(d * slopes)[:, None]], [d], [setting], [d == 0])
    rule = fit_signal_rule(data, 0)
    assert rule.share == 0.25
    probe = np.array([[0.], [1.]])
    # Both leaves predict the same majority label under ordinary classification.
    np.testing.assert_array_equal(rule.tree.predict(probe), [0, 0])
    np.testing.assert_array_equal(rule.groups(probe), [0, 1])
    np.testing.assert_allclose(rule.s, [0.6, -0.6])
    assert np.isclose(slopes[d > 0].mean(), 0.)
