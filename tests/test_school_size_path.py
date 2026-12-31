import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.school.school import fold
from experiments.school.school_cohorts import PENALTIES, fit_school_cohorts
from experiments.school.school_consensus_study import errors
from experiments.school.school_path import select_path
from experiments.school.school_size_path import _bins, fit_size_path, select_size_path


class SizePathTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(209)
        self.x, self.y = [], []
        for n in (24, 50, 51, 100, 101, 118)*3:
            x = np.c_[np.eye(3)[np.arange(n) % 3], rng.normal(size=(n, 2))]
            y = x[:, 3] + .4*rng.normal(size=n) + .1*x[:, 0]*rng.normal()
            self.x.append(x)
            self.y.append(y)

    def test_exact_bin_boundaries_and_refit(self):
        bins = _bins(self.x)
        assert_array_equal(bins, [0, 0, 1, 1, 2, 2]*3)
        penalties = (np.inf, 75., 5.)
        _, a, b = fit_size_path(self.x, self.y, eta=1., alphas=penalties)
        for group, alpha in enumerate(penalties):
            _, s, t = fit_school_cohorts(self.x, self.y, eta=1., alpha=alpha)
            assert_allclose(a[:, bins == group], s[:, bins == group])
            assert_allclose(b, t)

    def test_direct_group_validation(self):
        train = self.x, self.y
        (eta, alphas), profile = select_size_path(train)
        (ref, common), _ = select_path(train)
        self.assertEqual(eta, ref)
        bins = _bins(self.x)
        for g in range(3):
            best = profile[g, PENALTIES.index(alphas[g])]
            self.assertLessEqual(best, profile[g, PENALTIES.index(common)] + 1.e-12)
        for alpha in (5., 50., np.inf):
            values = []
            for i in range(10):
                inner, held = fold(train, i)
                _, a, b = fit_school_cohorts(*inner, eta=eta, alpha=alpha)
                e = errors(held, a, b)
                values.append([np.sqrt(np.mean(np.concatenate(
                    [r for j, r in enumerate(e) if bins[j] == g])**2)) for g in range(3)])
            assert_allclose(profile[:, PENALTIES.index(alpha)], np.mean(values, 0), atol=1.e-8)

    def test_empty_bin_and_invalid_penalties(self):
        train = self.x[:4], self.y[:4]
        (_, alphas), profile = select_size_path(train)
        self.assertEqual(alphas[2], select_path(train)[0][1])
        self.assertTrue(np.isnan(profile[2]).all())
        for invalid in ((0., 1., 1.), (1.,), [np.nan]*3, ['bad']*3):
            with self.assertRaises(ValueError):
                fit_size_path(*train, eta=1., alphas=invalid)


if __name__ == '__main__':
    unittest.main()
