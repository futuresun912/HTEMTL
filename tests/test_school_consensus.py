import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import PreparedTasks
from experiments.school.school_centered import WithinSchool
from experiments.school.school_consensus import _loadings, fit_consensus, fit_school_consensus, pooled_shift
from experiments.school.school_offsets import offset_adjustment
from experiments.school.school_rank_one import _penalty, fit_rank_one, fit_school


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(703)
        self.w = np.array([.7, 1.4, -.9, .1, -1.])
        self.x = [rng.normal(size=(n, len(self.w))) for n in range(13, 54, 4)]
        self.y = [x @ self.w * (i + 4.) / 10. + .2*rng.normal(size=len(x)) + .2*i
                  for i, x in enumerate(self.x)]
        self.p = PreparedTasks(self.x, self.y, regression=True)
        self.hp = (1.2, .45, .03)

    def test_linear_solve(self):
        q = np.array([.1, 2., 10., .5])
        c = np.array([1., -3., .5, 2.])
        for eta in (0., .5, 100., 1.e6):
            matrix = np.diag(q + .2 + eta) - eta / len(q)
            assert_allclose(_loadings(q, c, .2, eta), np.linalg.solve(matrix, c),
                            rtol=1.e-9)

    def test_penalty_majorization(self):
        for s in np.logspace(-3, 3, 17):
            p, g, *_ = _penalty(s, *self.hp)
            for r in np.logspace(-3, 3, 19):
                bound = p + .5 * (g / s) * (r*r - s*s)
                self.assertLessEqual(_penalty(r, *self.hp)[0], bound + 1.e-9)

    def test_convergence_and_gradient(self):
        costs = []
        for steps in (1, 2, 3, 4, 8, 16, 80):
            m = fit_consensus(self.p, self.w, *self.hp, eta=.8, max_iter=steps)
            costs.append(m.objective)
        self.assertLessEqual(np.diff(costs).max(), 1.e-11)
        self.assertTrue(m.converged)
        u, s, vt = np.linalg.svd(m.W, full_matrices=False)
        assert_allclose(m.W, m.reconstruct(), atol=1.e-12)
        assert_allclose(s[1:], 0., atol=1.e-12)
        cost, grad = self.p.loss(m.W)
        penalty, slope, *_ = _penalty(s[0], *self.hp)
        diff = m.W - m.W.mean(axis=1, keepdims=True)
        self.assertAlmostEqual(cost + penalty + .4*np.sum(diff*diff), m.objective, places=10)
        grad += .8*diff + m.W * (slope / s[0])
        assert_allclose(grad @ vt[0], 0., atol=1.e-6)
        assert_allclose(grad.T @ u[:, 0], 0., atol=1.e-6)
        no_hidden = fit_consensus(self.p, self.w, *self.hp, eta=.8, hidden=False)
        assert_allclose(m.W, no_hidden.W)
        for layer in no_hidden.L:
            self.assertEqual(layer.left.size, 0)

    def test_unpenalized_consensus_matches_reference(self):
        ref = fit_rank_one(self.p, self.w, *self.hp)
        alt = fit_consensus(self.p, self.w, *self.hp)
        self.assertAlmostEqual(ref.objective, alt.objective, places=8)
        assert_allclose(ref.W, alt.W, atol=1.e-5)
        _, a, b = fit_school(self.x, self.y, gamma=.15)
        _, c, d = fit_school_consensus(self.x, self.y, eta=0., gamma=.15)
        assert_allclose(a, c, atol=1.e-5)
        assert_allclose(b, d, atol=1.e-5)

    def test_cached_intercepts(self):
        data = WithinSchool(self.x, self.y)
        expected = offset_adjustment((self.x, self.y), data)
        assert_allclose(pooled_shift(data, data.pooled(.001)[:, 0]), expected, atol=1.e-13)

    def test_nested_training_choice(self):
        from experiments.school.school_consensus_study import GRID, select_eta

        eta, scores = select_eta((self.x, self.y))
        self.assertEqual(tuple(scores), GRID)
        self.assertTrue(np.isfinite(list(scores.values())).all())
        self.assertEqual(scores[eta], min(scores.values()))

    def test_zero_and_low_signal(self):
        for scale in (0., 1.e-5):
            p = PreparedTasks(self.x, [y*scale for y in self.y], regression=True)
            m = fit_consensus(p, self.w*scale)
            assert_allclose(m.W, 0.)
            assert_allclose(m.reconstruct(), 0.)
            self.assertEqual(m.objective, p.loss.const)

    def test_invalid_inputs(self):
        for opts in (dict(eta=-1.), dict(eta=np.nan), dict(lam=0.),
                     dict(gamma=-1.), dict(max_iter=0), dict(max_iter=1.2)):
            with self.assertRaises(ValueError):
                fit_consensus(self.p, self.w, **opts)
        for start in (np.zeros_like(self.w), self.w[:-1], self.w * np.nan, self.w * 1j):
            with self.assertRaises(ValueError):
                fit_consensus(self.p, start)
        labels = [(v > 0.).astype(float) for v in self.y]
        with self.assertRaises(ValueError):
            fit_consensus(PreparedTasks(self.x, labels), self.w)
        with self.assertRaises(ValueError):
            fit_school_consensus(self.x, self.y, power=-.1)


if __name__ == '__main__':
    unittest.main()
