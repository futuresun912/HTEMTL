import unittest

import numpy as np

from htemtl.model import PreparedTasks, SharedTasks


class SharedTest(unittest.TestCase):
    def test_loss_and_start(self):
        rng = np.random.default_rng(805)
        for n, d in ((19, 6), (7, 18)):
            for regression in (False, True):
                x, y = rng.normal(size=(n, d)), rng.normal(size=(n, 4))
                if not regression:
                    y = np.sign(y)
                    y[:, 0] = y[:, 0] > 0
                old = PreparedTasks([x]*4, list(y.T), regression)
                shared = SharedTasks(x, y, regression)
                x[:] = 0.
                y[:] = 0.
                for scale in (1., 1e3):
                    w = rng.normal(size=(d, 4)) * scale
                    a, da = old.loss(w)
                    b, db = shared.loss(w)
                    np.testing.assert_allclose(a, b, rtol=1e-12)
                    np.testing.assert_allclose(da, db, atol=1e-10)
                np.testing.assert_allclose(old.stl(), shared.stl(), atol=1e-9)

    def test_shallow_progressive_and_maps(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(100, 8))
        y = rng.normal(size=(100, 5))
        for regression in (True, False):
            targets = y if regression else y > 0
            methods = [PreparedTasks([x]*5, list(targets.T), regression),
                       SharedTasks(x, targets, regression)]
            for hidden in (True, False):
                args = dict(max_iter=9, hidden=hidden, compact=True)
                a, b = [p.fit(**args) for p in methods]
                for depth in (1, 2):
                    if depth == 2:
                        a, b = [p.fit(depth=2, init=m, **args)
                                for p, m in zip(methods, (a, b))]
                    np.testing.assert_allclose(a.W, b.W, atol=2e-7)
                    self.assertAlmostEqual(a.objective, b.objective, places=7)
                    np.testing.assert_allclose(b.W, b.reconstruct(), atol=1e-10)

    def test_invalid(self):
        x = np.ones((3, 4))
        for y in (np.zeros(3), np.zeros((3, 0)), np.ones((4, 2)),
                  np.array([[-1.], [0.], [1.]]), np.full((3, 1), np.nan)):
            with self.assertRaises(ValueError):
                SharedTasks(x, y)
