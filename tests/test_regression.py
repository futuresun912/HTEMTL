"""Check sample-space solves against separate feature-space systems."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl import PreparedTasks


class RegressionTests(unittest.TestCase):
    def test_reweighted_mixed_design(self):
        rng = np.random.default_rng(3109)
        x = [rng.normal(size=(20, n)).T for n in (9, 10, 1, 25, 9)]
        x[-1][2] = x[-1][0]
        y = [rng.normal(size=len(a)) for a in x]
        weights = np.array([.4, 1., 2., 3., 4.])
        p = PreparedTasks(x, y, regression=True).reweighted(weights)
        self.assertEqual(p.loss._gram.shape, (2, 20, 20))
        expected = []
        beta = .01
        for a, b, w in zip(x, y, weights):
            expected.append(np.linalg.solve(
                a.T @ a + len(a)*beta/w*np.eye(20), a.T @ b))
        for a in x + y:
            a[:] = np.nan
        fitted = p.stl(beta)
        assert_allclose(fitted, np.column_stack(expected), atol=1.e-11)
        assert_allclose(p.loss(fitted)[1] + beta*fitted, 0., atol=1.e-12)
