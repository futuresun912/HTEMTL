"""Pooled grid scores and progressive gradient storage."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.school.school import _validation_rmse, candidates
from htemtl import model


class SchoolCVTests(unittest.TestCase):
    def test_grid_scores_and_order(self):
        rng = np.random.default_rng(331)
        x = [rng.normal(size=(n, 4)) for n in (12, 9, 19)]
        y = [rng.normal(size=len(a)) for a in x]
        rows = list(candidates((x, y), ablate=True))
        validation = ([a[:n] for a, n in zip(x, [1, 4, 11])],
                      [a[:n] for a, n in zip(y, [1, 4, 11])])
        ref = [model.metrics(*validation, w, regression=True)[0] for _, _, w in rows]
        assert_allclose(_validation_rmse(validation, rows), ref, atol=1.e-14, rtol=0.)
        assert_allclose(_validation_rmse(validation, rows[::-1]), ref[::-1], atol=1.e-14, rtol=0.)

    def test_nonfinite_and_scaled_residuals(self):
        val = [np.ones((1, 1)), np.ones((3, 1))], [np.zeros(1), np.zeros(3)]
        for scale in (1.e200, 1.e-200):
            values = _validation_rmse(val, [("first", (), np.array([[0., scale]])),
                                           ("second", (), np.array([[scale, 0.]]))])
            assert_allclose(np.array(values)/scale, [np.sqrt(.75), .5])
        with self.assertRaises(ValueError):
            _validation_rmse(val, [("invalid", (), np.array([[np.nan, 1.]]))])

    def test_reverse_pass_preserves_input_and_prior_results(self):
        rng = np.random.default_rng(332)
        for d, t in ((8, 3), (3, 8)):
            x = rng.normal(size=(t, 7, d))
            y = rng.normal(size=(t, 7))
            loss = model.PreparedTasks(x, y, regression=True).loss
            for hidden in (True, False):
                hp = (loss, .2, .01, .3, 3, .7, hidden)
                dim = d*t + 4*min(d, t)*(t + hidden*d)
                a = rng.normal(size=dim)
                saved = a.copy()
                value, grad = model._objective(a, *hp)
                g0 = grad.copy()
                b = rng.normal(size=dim)
                plus = model._objective(a + 1.e-6*b, *hp)[0]
                minus = model._objective(a - 1.e-6*b, *hp)[0]
                assert_array_equal(a, saved)
                assert_array_equal(grad, g0)
                self.assertFalse(np.shares_memory(a, grad))
                assert_allclose((plus - minus)/2.e-6, grad @ b, rtol=2.e-6)
