import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.school.school import fold
from experiments.school.school_cohorts import (_adjust, _folds, _sums, fit_school_cohorts,
                            select_cohorts, PENALTIES)
from experiments.school.school_consensus import fit_school_consensus
from experiments.school.school_consensus_study import errors, GRID, select_eta


class CohortTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(917)
        self.x, self.y = [], []
        for j, n in enumerate((11, 20, 37, 46)):
            z = np.eye(3)[np.arange(n) % min(j+1, 3)]
            a = np.c_[z, rng.normal(size=(n, 2))]
            b = a[:, 3] + .4 * j * a[:, 0] + rng.normal(size=n)
            self.x.append(a)
            self.y.append(b)
        self.train = self.x, self.y

    def test_constrained_solution_matches_kkt(self):
        stats = _sums(*self.train)
        _, a, b = fit_school_consensus(*self.train, eta=.5)
        effects = _adjust(stats, a, b, PENALTIES)
        assert_allclose(effects[0], 0.)
        for k, alpha in enumerate(PENALTIES[1:], start=1):
            for j, (x, y) in enumerate(zip(*self.train)):
                z = x[:, :3]
                n = z.sum(0)
                h = z.T @ z + alpha * np.eye(3)
                system = np.block([[h, n[:, None]], [n[None, :], np.zeros((1, 1))]])
                rhs = np.r_[z.T @ (y - x @ a[:, j] - b[j]), 0.]
                expected = np.linalg.solve(system, rhs)[:3]
                assert_allclose(effects[k, j], expected, atol=1.e-12)
                self.assertAlmostEqual(effects[k, j] @ n, 0.)
                assert_allclose(effects[k, j, n == 0], 0.)

    def test_fold_equivalence(self):
        for i, (x, y, xv, yv, task) in enumerate(_folds(*self.train)):
            (a, b), (c, d) = fold(self.train, i)
            for j in range(len(x)):
                assert_array_equal(x[j], a[j])
                assert_array_equal(y[j], b[j])
                assert_array_equal(xv[task == j], c[j])
                assert_array_equal(yv[task == j], d[j])

    def test_held_out_error_matches_direct_refits(self):
        (eta, alpha), scores = select_cohorts(self.train)
        _, means = select_eta(self.train)
        assert_allclose(scores[:, 0], [means[k] for k in GRID], atol=1.e-12)
        self.assertEqual(scores.min(), scores[GRID.index(eta), PENALTIES.index(alpha)])
        k = PENALTIES.index(50.)
        vals = []
        for i in range(10):
            inner, valid = fold(self.train, i)
            _, a, b = fit_school_cohorts(*inner, eta=eta, alpha=PENALTIES[k])
            e = np.concatenate(errors(valid, a, b))
            vals.append(np.sqrt(np.mean(e**2)))
        self.assertAlmostEqual(np.mean(vals), scores[GRID.index(eta), k])

    def test_preserves_school_means_and_model(self):
        base, a, b = fit_school_consensus(*self.train, eta=.5)
        off, c, d = fit_school_cohorts(*self.train, eta=.5, alpha=np.inf)
        on, p, q = fit_school_cohorts(*self.train, eta=.5, alpha=35.)
        assert_allclose(base.W, on.W)
        assert_allclose(base.W, off.W)
        assert_allclose(a, c)
        assert_allclose(b, d)
        self.assertGreater(np.linalg.norm(p - a), 0.)
        for j, x in enumerate(self.x):
            self.assertAlmostEqual(np.mean(x @ p[:, j] + q[j]), np.mean(x @ a[:, j] + b[j]))

    def test_invalid_settings(self):
        for alpha in (0., -1., np.nan, 1j, 'invalid'):
            with self.assertRaises(ValueError):
                fit_school_cohorts(*self.train, eta=1., alpha=alpha)
        _, a, _ = fit_school_cohorts(*self.train, eta=.5, alpha=np.nextafter(0., 1.))
        self.assertTrue(np.isfinite(a).all())
        with self.assertRaises(ValueError):
            select_cohorts(([a[:9] for a in self.x], [b[:9] for b in self.y]))
        for value in ([0., 0., 0.], [1., 1., 0.], [.5, .5, 0.]):
            self.x[0][0, :3] = value
            with self.assertRaises(ValueError):
                select_cohorts(self.train)


if __name__ == '__main__':
    unittest.main()
