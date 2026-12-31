"""Tests for the Gaussian-design initializer and profiled optimizer."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import _Loss, _profile
from experiments.synthetic.refine import affinity, initialize, posterior, preconditioned, remove_hidden, stabilize


class RefinementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(715)
        x = rng.normal(size=(5, 60, 40))
        y = np.sign(x @ rng.normal(size=(40, 1))).squeeze(-1)
        self.data = x, y

    def test_covariance_and_posterior(self):
        x, y = self.data
        raw = np.array([[1., 2., -1.], [2., 1., 1.], [-1., 1., 1.]])
        cov = stabilize(raw)
        assert_allclose(np.diag(cov), 1.)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0.)
        start, matrix = initialize((x, y))
        self.assertTrue(np.isfinite(start).all())
        self.assertGreater(np.linalg.eigvalsh(matrix).min(), 0.)
        self.assertEqual(affinity(start, .20).shape, (5, 5))

    def test_task_permutation(self):
        x, y = self.data
        order = [3, 1, 4, 0, 2]
        _, cov = initialize(self.data)
        w = posterior(self.data, cov)
        other = posterior((x[order], y[order]), cov[order][:, order])
        assert_allclose(w[:, order], other, atol=1.e-9)

    def test_signed_label_equivariance(self):
        x, y = self.data
        signs = np.array([1, -1, -1, 1, 1])
        base, _ = initialize((x, y))
        flipped, _ = initialize((x, signs[:, None]*y))
        assert_allclose(base*signs, flipped, atol=1.e-8)

    def test_objective_and_ablation(self):
        w, k = initialize(self.data)
        loss = _Loss(*self.data, regression=False)
        hp = (.3, .03, .005)
        h, values = preconditioned(loss, w, k, hp, 4)
        self.assertGreater(len(values), 1)
        self.assertTrue(np.all(np.diff(values) < 0))
        target = (loss(h.W)[0] + _profile(h.W, *hp[:2])[0]
                  + .5*hp[2]*np.sum(h.W**2))
        assert_allclose(values[-1], target)
        h0 = remove_hidden(h)
        assert_allclose(h0.W @ h0.Z[0], h.W @ h.Z[0] + h.L[0] @ h.W,
                        atol=1.e-10)
        assert_allclose(h0.L[0], 0.)


if __name__ == '__main__':
    unittest.main()
