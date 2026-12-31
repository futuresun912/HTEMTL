"""Equivalence and memory bounds for unequal-length binary tasks."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.benchmarks.uneven import _Reference
from experiments.synthetic.task_updates import curvature
from htemtl import PreparedTasks
from htemtl.spectral_step import _values


class UnevenTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(140)
        sizes = [18, 8, 9, 16, 1, 33, 9, 32, 17, 35, 18]
        x = [rng.normal(size=(7, n)).T for n in sizes]
        y = [np.sign(a[:, 0]) if i % 2 else a[:, 0] > 0 for i, a in enumerate(x)]
        self.ref, self.new = _Reference(x, y), PreparedTasks(x, y)
        self.w = rng.normal(size=(7, len(x)))
        for array in x + y:
            array[:] = 0

    def test_exact_views_and_limits(self):
        old, new = self.ref.loss, self.new.loss
        self.assertLess(len(new._blocks), len(old.batches))
        for (idx, a, n), (ids, b, m) in zip(old.batches, new.batches, strict=True):
            self.assertEqual(n, m)
            assert_array_equal(idx, ids)
            assert_array_equal(a, b)
            self.assertTrue(any(np.shares_memory(b, block) for _, block, _, _ in new._blocks))
        for idx, a, n, mask in new._blocks:
            if mask is not None:
                self.assertLessEqual(a.size, 65_536)
                self.assertLessEqual(8*a.shape[1], 9*n.min())
                assert_array_equal(a[mask], 0.)
        # Nearby large designs should still have no padding.
        x = [np.ones((n, 512)) for n in [64, 65]]
        large = PreparedTasks(x, [a[:, 0] for a in x])
        self.assertTrue(all(mask is None for *_, mask in large.loss._blocks))

    def test_margins_and_unpadded_consumers(self):
        old, new = self.ref.loss, self.new.loss
        w = self.w
        for scale in (0., 1., 1.e3):
            v, g = old(w*scale)
            current, gradient = new(w*scale)
            assert_allclose(current, v, rtol=1.e-13)
            assert_allclose(gradient, g, atol=1.e-13)
        assert_allclose(_values(new, [w, -w]), [old(w)[0], old(-w)[0]], rtol=1.e-13)
        assert_allclose(curvature(old, w), curvature(new, w), atol=1.e-12)

    def test_complete_fits(self):
        for compact in (True, False):
            for depth in (1, 2):
                opts = dict(depth=depth, compact=compact, max_iter=8)
                a, b = self.ref.fit(**opts), self.new.fit(**opts)
                assert_allclose(a.W, b.W, atol=1.e-9)
                assert_allclose(a.objective, b.objective, atol=1.e-10)
                assert_allclose(b.W, b.reconstruct(), atol=1.e-12)
