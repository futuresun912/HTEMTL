"""Verify lifted objectives, predictions and rank-deficient training folds."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import PreparedTasks
from htemtl.wide import WideTasks


class WideTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(230)
        self.xs = [self.rng.normal(size=(m, 80)) for m in (11, 8, 7)]
        self.ys = [np.sign(x[:, 1]) for x in self.xs]

    def test_basis_and_lift(self):
        for duplicate in (False, True):
            if duplicate:
                self.xs[1][0] = self.xs[0][1]
            p = WideTasks(self.xs, self.ys)
            n = sum(map(len, self.xs))
            q = p._lift(np.eye(n))
            self.assertEqual(p._triangular is None, duplicate)
            assert_allclose(q.T @ q, np.eye(n), atol=1.e-11)
            x = np.vstack(self.xs)
            assert_allclose(x @ q @ q.T, x, atol=1.e-11)
            m = p.fit(depth=3, max_iter=5)
            assert_allclose(m.W, m.reconstruct(), atol=1.e-10)

    def test_matched_iterations(self):
        for reg in (False, True):
            p = WideTasks(self.xs, self.ys, regression=reg)
            old = PreparedTasks(self.xs, self.ys, regression=reg)
            assert_allclose(p.stl(max_iter=5), old.stl(max_iter=5), atol=1.e-10)
            for d in (1, 2, 3):
                for h in (True, False):
                    opts = dict(depth=d, hidden=h, gamma=.003, beta=.1, max_iter=5)
                    baseline = old.fit(**opts, compact=True)
                    m = p.fit(**opts)
                    self.assertAlmostEqual(m.objective, baseline.objective, places=7)
                    assert_allclose(m.W, baseline.W, atol=1.e-7)
                    assert_allclose(m.reconstruct(), m.W, atol=1.e-10)
                    for a, b in zip(m.L, baseline.L):
                        assert_allclose(a.dense(), b.dense(), atol=1.e-7)

    def test_regression_snapshot(self):
        self.xs[2][0] = self.xs[2][1] + 1.e-8
        p = WideTasks(self.xs, self.ys, regression=True)
        self.assertIsNone(p._triangular)
        expected = p.stl()
        self.xs[0][:] = 5
        self.ys[0][:] = 3
        assert_allclose(p.stl(), expected, atol=1.e-12)
        with self.assertRaises(ValueError):
            WideTasks([np.ones((5, 3))], [np.ones(5)])
        with self.assertRaises(ValueError):
            p.fit(depth=0)
        with self.assertRaises(ValueError):
            p.fit(beta=np.nan)


if __name__ == "__main__":
    unittest.main()
