import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.images.fashion_kernel import centered, multiscale, shrink_tasks
from experiments.images.fashion_predict import fit_fashion
from experiments.images.fashion_rank import PENALTY, fit_pair
from htemtl.model import PreparedTasks


class PredictTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(9211)
        self.x = rng.integers(0, 256, (3, 8, 784), dtype=np.uint8)
        self.y = np.tile([1., 1., 1., 1., -1., -1., -1., -1.], (3, 1))
        self.q = rng.integers(0, 256, (10, 784), dtype=np.uint8)

    def test_score_agreement(self):
        t, q = centered(multiscale(self.x.reshape(-1, 784)), multiscale(self.q), rank=9)
        train, query = shrink_tasks(t.reshape(3, 8, -1), np.stack([q]*3), fraction=0.)
        fold = PreparedTasks(*train)
        for depth, (_, w) in enumerate(fit_pair(fold, fold.stl(.1, 50), PENALTY), 1):
            model = fit_fashion(self.x, self.y, depth=depth, rank=9)
            expected = np.column_stack([a @ b for a, b in zip(query[0], w.T)])
            assert_allclose(model.predict(self.q), expected, atol=2.e-5)

    def test_order_and_isolation(self):
        self.y = self.y[:, ::-1] > 0
        model = fit_fashion(self.x, self.y, rank=9)
        prior = model.predict(self.q, batch_size=3)
        self.x[:] = 0
        self.q[-1] = 0
        assert_allclose(prior[:-1], model.predict_encoded(multiscale(self.q[:-1])), atol=2.e-5)
        assert_allclose(model.predict(self.q[:1]), prior[:1], atol=2.e-5)

    def test_recheck_near_boundary(self):
        model = fit_fashion(self.x, self.y, rank=9)
        z = multiscale(self.q[:1])
        # Make the approximate score exactly zero. The other columns
        # must then also use the precise coefficients on that row.
        model.coefficients[:] = 0.
        model.bias[:] = 0.
        actual = model.predict_encoded(z)
        model.coefficients = model.precise
        expected = model.predict_encoded(z)
        self.assertGreater(np.max(np.abs(expected)), .001)
        assert_allclose(actual, expected, atol=1.e-12)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            fit_fashion(self.x, self.y[:, :-1], rank=9)
        with self.assertRaises(ValueError):
            fit_fashion(self.x, self.y, rank=24)
        m = fit_fashion(self.x, self.y, rank=9)
        for query in (self.q[0], self.q[:, 1:], self.q[:0], self.q*1.j):
            with self.assertRaises(ValueError):
                m.predict(query)
        with self.assertRaises(ValueError):
            m.predict(self.q, batch_size=0)
        with self.assertRaises(ValueError):
            m.predict_encoded(self.q)
