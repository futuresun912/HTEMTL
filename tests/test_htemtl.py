"""Numerical equivalence, finite differences and API regression tests."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

import htemtl.model as ht
from experiments.synthetic.synthetic import grouping, synthetic
from experiments.synthetic.subspace import lrr, precision, GRAPHS
from experiments.school.school import fold, transform


class SolverTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(641)
        self.x = [self.rng.normal(size=(n, 6)) for n in (25, 17, 25, 16)]
        self.y = [np.sign(a @ self.rng.normal(size=6)) for a in self.x]

    def test_envelope(self):
        for d, t in [(6, 4), (4, 6), (6, 6)]:
            W = self.rng.normal(size=(d, t))
            W[:, -1] = W[:, 0]
            for gamma in (.01, 1., 1.e4):
                val, grad = ht._envelope(W, .4, gamma)
                ref = ht._profile(W, .4, gamma)
                assert_allclose(val, ref[0], atol=1.e-11)
                assert_allclose(grad, ref[1], atol=1.e-11)
                for hidden in (True, False):
                    Z, L = ht._terminal(W, .4, gamma, hidden)
                    R = W - L @ W - W @ Z
                    dense = (.2 * np.sum(R**2) + gamma *
                             (np.linalg.norm(L, 'nuc') + np.linalg.norm(Z, 'nuc')))
                    assert_allclose(val, dense, atol=1.e-11)
                    assert_allclose(grad, .4 * (R - L.T @ R - R @ Z.T), atol=1.e-11)

    def test_directional_derivatives(self):
        for regression in (True, False):
            loss = ht._Loss(self.x, self.y, regression)
            for depth in (1, 2, 3):
                for hidden in (True, False):
                    d, t = loss.shape
                    n = d*t + 2*(depth-1)*min(d, t)*(t + hidden*d)
                    x = self.rng.normal(scale=.35, size=n)

                    def fn(z):
                        return ht._objective(z, loss, .21, .054, .03, depth, .7, hidden)

                    _, grad = fn(x)
                    for _ in range(4):
                        direction = self.rng.normal(size=n)
                        f1 = fn(x + 1.e-6*direction)[0]
                        f0 = fn(x - 1.e-6*direction)[0]
                        assert_allclose((f1-f0)/2.e-6, grad @ direction, rtol=2.e-6, atol=1.e-7)

    def test_ridge(self):
        w = ht.stl(self.x, self.y, beta=.3, regression=True)
        for a, b, v in zip(self.x, self.y, w.T):
            assert_allclose(a.T @ (a @ v-b) / len(a) + .3*v, 0., atol=1.e-12)

    def test_shallow_ablation(self):
        h = ht.fit(self.x, self.y, hidden=True)
        h0 = ht.fit(self.x, self.y, hidden=False)
        self.assertGreater(np.linalg.norm(h.L[0]), 0.)
        assert_allclose(h.W, h0.W, atol=1.e-10)
        assert_allclose(h.Z[0]*2, h0.Z[0], atol=1.e-10)
        assert_allclose(h0.L[0], 0.)

    def test_chain_and_loss(self):
        for hidden in (False, True):
            h = ht.fit(self.x, self.y, hidden=hidden, depth=3, phi=.7)
            w = h.W1
            val = .005 * np.sum(w*w)
            for i, (z, l) in enumerate(zip(h.Z, h.L)):
                if not hidden:
                    assert_allclose(l, 0.)
                if i == 2:
                    assert_allclose(w, h.W, atol=1.e-10)
                next_w = w @ z + l @ w
                val += (.05 * np.sum((w-next_w)**2) + .01 *
                        (np.linalg.norm(z, 'nuc') + np.linalg.norm(l, 'nuc'))) / .7**i
                w = next_w
            val += ht._Loss(self.x, self.y, False)(h.W)[0]
            # The factor surrogate majorizes the nuclear norm at finite iterates.
            self.assertLessEqual(val, h.objective + 1.e-10)

    def test_metrics(self):
        X = [np.array([[-1.], [1.]]), np.zeros((3, 1))]
        y = [np.array([0, 1]), np.array([-1, 1, 1])]
        w = np.ones((1, 2))
        assert_allclose(ht.metrics(X, y, w), [.2, .75])
        assert_allclose(ht.metrics(X, y, w, regression=True), [np.sqrt(.8), .8])
        with self.assertRaises(ValueError):
            ht.fit(X, [y[0], [2, 3, 4]])
        with self.assertRaises(ValueError):
            ht.fit(X, y, gamma=0)
        with self.assertRaises(ValueError):
            ht.metrics(X, [y[0], [1, 1, 1]], w)

    def test_pooled_metrics_extreme_scale(self):
        x = [np.ones((1, 1)), np.ones((3, 1))]
        y = [np.zeros(len(a)) for a in x]
        for scale in (1.e200, 1.e-200):
            w = np.array([[0., -scale]])
            result = ht.metrics(x, y, w, regression=True)
            assert_allclose(np.array(result) / scale, [np.sqrt(.75), .75])
        for invalid in (np.nan, np.inf, 1j):
            with self.assertRaises(ValueError):
                ht.metrics(x, y, [[1., invalid]], regression=True)

    def test_reject_overflow_before_thresholding_and_ranking(self):
        x = [np.array([[-2.], [2.]])]
        for regression in (True, False):
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                ht.metrics(x, [[0., 1.]], [[1.e308]], regression=regression)

    def test_real_inputs_and_vector_shapes(self):
        from htemtl.wide import SharedWideTasks
        x, y = np.eye(4, 5), np.array([0., 1., 0., 1.])
        ref = ht.stl([x], [y], regression=True)
        for vector in (y[None, :], y[:, None]):
            assert_allclose(ht.stl([x], [vector], regression=True), ref)
        for wrong in (y.reshape(2, 2), y[None, None, :], y.astype(complex)):
            with self.assertRaises(ValueError):
                ht.PreparedTasks([x], [wrong])
        for a, b in ((x+1j, y), (x, y+1j)):
            with self.assertRaises(ValueError):
                ht.PreparedTasks([a], [b])
            for cls in (ht.SharedTasks, SharedWideTasks):
                with self.assertRaises(ValueError):
                    cls(a, b[:, None])

    def test_covariance_start(self):
        W = self.rng.normal(size=(8, 5))
        assert_allclose(lrr(W), np.eye(5))
        W[:, -1] = W[:, 0]
        P = lrr(W)
        assert_allclose(P @ P, P, atol=1.e-12)
        self.assertEqual(np.linalg.matrix_rank(P), 4)
        for graph in GRAPHS:
            precision_matrix = precision(W, *graph)
            self.assertGreater(np.linalg.eigvalsh(precision_matrix).min(), 0.)

    def test_fold_isolation(self):
        data = (self.x, [np.arange(len(a)) for a in self.x])
        seen = [[] for _ in self.x]
        for j in range(10):
            train, valid = fold(data, j)
            for i, (t, v) in enumerate(zip(train[1], valid[1])):
                self.assertEqual(len(np.intersect1d(t, v)), 0)
                seen[i].extend(v)
            a, _, scale = transform(train, valid, .6)
            shifted = ([x+50 for x in valid[0]], [y+50 for y in valid[1]])
            b, _, scale2 = transform(train, shifted, .6)
            self.assertEqual(scale, scale2)
            for u, v in zip(a[0]+a[1], b[0]+b[1]):
                assert_allclose(u, v)
        for ids, x in zip(seen, self.x):
            self.assertEqual(sorted(ids), list(range(len(x))))

    def test_synthetic_groups(self):
        tr, va, te, truth = synthetic(0)
        self.assertEqual(tr[0].shape, (20, 200, 150))
        self.assertEqual(va[0].shape, te[0].shape)
        self.assertEqual(np.linalg.matrix_rank(truth), 16)
        self.assertAlmostEqual(grouping(truth.T @ truth), 1.)
        self.assertAlmostEqual(grouping(np.eye(20)), .5)


if __name__ == '__main__':
    unittest.main()
