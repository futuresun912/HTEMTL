"""Check sample separation, train-only PCA and per-image transforms."""
import unittest

import numpy as np

from experiments.images.image_experiment import pairs, pca, tasks
from experiments.images.descriptors import descriptor


class ImageTests(unittest.TestCase):
    def test_disjoint_pairs(self):
        for n, m in [(10, 100), (100, 400)]:
            y = np.repeat(np.arange(10), 9*n)
            w = np.repeat(np.arange(10), 2*m)
            tr, va, te = pairs(y, w, n, m, np.random.default_rng(19))
            self.assertEqual(tr.shape, (45, 2*n))
            self.assertEqual(np.unique(tr).size, tr.size)
            self.assertEqual(np.intersect1d(va, te).size, 0)
            for idx in [va, te]:
                self.assertEqual(idx.shape, (45, 2*m))
                np.testing.assert_array_equal(w[idx[:, 0]], y[tr[:, 0]])
                np.testing.assert_array_equal(w[idx[:, -1]], y[tr[:, -1]])

    def test_heldout_invariance(self):
        rng = np.random.default_rng(11)
        X, q = rng.normal(size=(40, 9)), rng.normal(size=(24, 9))
        a, b, _ = pca(X, q, 5)
        c, d, _ = pca(X, q + 99, 5)
        np.testing.assert_allclose(a, c)
        first = tasks([a.reshape(2, 20, 5), b.reshape(2, 12, 5)])
        second = tasks([c.reshape(2, 20, 5), d.reshape(2, 12, 5)])
        np.testing.assert_allclose(first[0][0], second[0][0])
        self.assertTrue(np.isfinite(first[0][0]).all())

    def test_descriptor_is_rowwise(self):
        rng = np.random.default_rng(21)
        for color, width in [(False, 784), (True, 3072)]:
            x = rng.integers(0, 256, (4, width), dtype=np.uint8)
            x[0] = 0
            z = descriptor(x, color)
            self.assertTrue(np.isfinite(z).all())
            np.testing.assert_allclose(z[2:], descriptor(x[2:], color), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
