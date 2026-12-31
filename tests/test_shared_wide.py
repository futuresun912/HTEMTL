"""One row basis for all aligned targets, with lifting back to feature space."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import SharedTasks
from htemtl.wide import SharedWideTasks


class SharedWideTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5857)
        self.x = rng.normal(size=(30, 120)) / 5
        self.y = rng.normal(size=(30, 6))

    def test_matched_updates(self):
        for reg in (False, True):
            y = self.y if reg else self.y > 0
            old, new = [cls(self.x, y, regression=reg, gtol=0) for cls in (SharedTasks, SharedWideTasks)]
            assert_allclose(old.stl(max_iter=6), new.stl(max_iter=6), atol=1.e-9)
            # L-BFGS uses the infinity norm of the gradient. With a larger
            # cap the two coordinate systems need not stop on the same step.
            for w in (SharedTasks(self.x, y, reg).stl(), SharedWideTasks(self.x, y, reg).stl()):
                _, gradient = old.loss(w)
                self.assertLess(np.linalg.norm(gradient + .01*w), 3.e-5)

            for depth in (1, 2, 3):
                for hidden in (False, True):
                    opts = dict(depth=depth, hidden=hidden, beta=.02, max_iter=6, gamma=.002)
                    a = old.fit(compact=True, **opts)
                    b = new.fit(**opts)
                    assert_allclose(a.W, b.W, atol=1.e-7)
                    assert_allclose(a.objective, b.objective, atol=1.e-9)
                    assert_allclose(b.W, b.reconstruct(), atol=1.e-10)
                    for x, ymap in zip(a.L, b.L):
                        assert_allclose(x.dense(), ymap.dense(), atol=1.e-7)

    def test_dependent_rows_and_snapshot(self):
        for duplicate in (False, True):
            x, y = self.x.copy(), self.y.copy()
            if duplicate:
                x[0] = x[1]
            original = x.copy()
            task = SharedWideTasks(x, y, regression=True)
            self.assertEqual(task._triangular is None, duplicate)
            assert_allclose(x, original)
            q = task._lift(np.eye(len(x)))
            assert_allclose(q.T @ q, np.eye(len(x)), atol=1.e-11)
            assert_allclose(x @ q @ q.T, x, atol=1.e-11)
            w = task.stl()
            x.fill(0)
            y.fill(0)
            assert_allclose(w, task.stl(), atol=1.e-11)

    def test_more_targets_than_rows(self):
        m = SharedWideTasks(self.x[:4], self.y[:4] > 0).fit(depth=2, max_iter=5)
        self.assertEqual(m.W.shape, (120, 6))
        assert_allclose(m.W, m.reconstruct(), atol=1.e-11)

    def test_input_errors(self):
        for cls in (SharedTasks, SharedWideTasks):
            for tol in (-1., np.nan, np.inf):
                with self.assertRaises(ValueError):
                    cls(self.x, self.y > 0, gtol=tol)

        for x, y in ((self.x.T, self.y), (self.x[:, :3], self.y), (self.x, self.y[2:]),
                     (self.x, self.y), (self.x, self.y[:, 0]), (self.x*np.nan, self.y > 0)):
            with self.assertRaises(ValueError):
                SharedWideTasks(x, y)
