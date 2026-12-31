"""Small-map equality, implicit warm starts and feature isolation."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

import htemtl.model as ht
from experiments.images.fashion_features import project


class CompactTests(unittest.TestCase):
    def test_factor_maps(self):
        rng = np.random.default_rng(600)
        for d, t in ((9, 4), (4, 9)):
            x = rng.normal(size=(t, 20, d))
            y = np.sign(x[:, :, 0])
            for hidden in (True, False):
                for depth in (1, 2, 3):
                    opts = dict(depth=depth, hidden=hidden, max_iter=8, gamma=.001)
                    ref = ht.fit(x, y, **opts)
                    model = ht.fit(x, y, **opts, compact=True)
                    assert_allclose(model.W, ref.W, atol=1e-8)
                    assert_allclose(model.reconstruct(), model.W, atol=1e-12)
                    self.assertAlmostEqual(model.objective, ref.objective, places=8)
                    for a, b in zip(model.Z + model.L, ref.Z + ref.L):
                        self.assertEqual(a.shape, b.shape)
                        assert_allclose(a.dense(), b, atol=1e-8)
                        v = rng.normal(size=b.shape[0])
                        assert_allclose(a @ v, b @ v, atol=1e-8)
                        assert_allclose(v @ a, v @ b, atol=1e-8)
                        with self.assertRaises(MemoryError):
                            a.dense(1)

    def test_implicit_maps_and_reuse(self):
        rng = np.random.default_rng(223)
        x = rng.normal(size=(4, 12, 60))
        y = x[:, :, 0]
        with patch.object(ht.FactorMap, "dense", side_effect=AssertionError):
            data = ht.PreparedTasks(x, y, regression=True)
            h = data.fit(compact=True, max_iter=9)
            p = data.fit(compact=True, init=h, depth=2, max_iter=9)
            assert_allclose(p.reconstruct(), p.W, atol=1e-12)
            self.assertLessEqual(p.L[0].left.shape[1], len(x))

    def test_whitening(self):
        rng = np.random.default_rng(146)
        x = rng.normal(size=(30, 14))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        a, b = project(x[:20], x, d=10, whitening=.5)
        c, _ = project(x[:20], x[20:]+3, d=10, whitening=.5)
        assert_allclose(a.T @ a, np.eye(10), atol=1e-9)
        assert_allclose(a, c, atol=1e-10)
        assert_allclose(a, b[:20], atol=1e-10)
        for power in (-.01, .7, np.nan):
            with self.assertRaises(ValueError):
                project(x, x, d=3, whitening=power)
