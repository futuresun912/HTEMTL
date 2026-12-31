"""Check the actual nuclear-norm objective and the empirical records."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

from experiments import RESULTS
from htemtl.model import PreparedTasks
from htemtl.spectral_pair import _block, _profile, fit
from experiments.synthetic.spectral_study import (ARMS, CONFIRM, RATES_SELECTED, first_cost, fixed, population,
                            select)


def direct(m, p, lam, gamma, beta, phi):
    """Evaluate the unprofiled paper objective on small dense arrays."""
    value = p.loss(m.W)[0] + .5*beta*np.sum(m.W1**2)
    w = m.W1
    for i, (z, l) in enumerate(zip(m.Z, m.L)):
        a, b = z.dense(), l.dense()
        q = w @ a + b @ w
        value += (.5*lam*np.sum((w-q)**2) +
                  gamma*(np.linalg.norm(a, "nuc") + np.linalg.norm(b, "nuc")))/phi**i
        w = q
    return value


class SpectralTests(unittest.TestCase):
    def problem(self, d, t, regression=False):
        rng = np.random.default_rng(7715)
        x = [rng.normal(size=(i+12, d)) for i in range(t)]
        y = [a[:, 0] if regression else np.sign(a[:, 0]) for a in x]
        return PreparedTasks(x, y, regression), rng.normal(size=(d, t))

    def test_block_minimum(self):
        for a, b in ((3., 1.), (9., 0.), (.12, .12), (.8, .79)):
            x, v = _block(a, b, .01, .07, .2)
            def f(t):
                return (.105*t*t - .01*(a-b)*t + .07*(a+b)/t + .005*(a*a+b*b))
            result = minimize_scalar(f, bounds=(1.e-9, 50.), method="bounded",
                                     options={"xatol": 1.e-13})
            self.assertAlmostEqual(x, result.x, places=6)
            self.assertAlmostEqual(v, result.fun, places=10)
        assert_allclose(_block(0., 0., .1, .1, .1), (0., 0.))

    def test_unprofiled_cost(self):
        hp = (.02, .13, .4)
        for d, t in ((12, 5), (4, 11), (1, 1)):
            for reg in (False, True):
                p, q = self.problem(d, t, reg)
                for depth in (1, 2):
                    for hidden in (False, True):
                        m, history = fit(p, q, *hp, depth=depth, hidden=hidden, phi=.75,
                                         steps=3, rate=10.)
                        assert_allclose(m.reconstruct(), m.W, atol=1.e-11)
                        self.assertAlmostEqual(m.objective, direct(m, p, *hp, .75), places=10)
                        self.assertTrue(np.all(np.diff(history) < 0))
                        if not hidden:
                            for l in m.L:
                                assert_allclose(l.dense(), 0.)

    def test_spectral_gradient(self):
        rng = np.random.default_rng(7718)
        q = rng.normal(size=(13, 6))
        for hidden in (False, True):
            for depth in (1, 2):
                def f(w):
                    return _profile(w, .013, .31, .6, depth, hidden, .8)
                g = f(q)[1]
                for _ in range(3):
                    direction = rng.normal(size=q.shape)
                    h = direction*1.e-5
                    actual = (f(q+h)[0] - f(q-h)[0])/2.e-5
                    self.assertAlmostEqual(actual, np.sum(g*direction), places=6)

    def test_fixed_output_and_zero(self):
        p, q = self.problem(4, 4)
        self.assertEqual(fixed(p, np.zeros_like(q), (.01, .1, 1.))["saving"], 0.)
        for mode in (np.eye(4), q, np.diag([2., 1., .5, 0.]), np.zeros_like(q)):
            hp = (.01, .1, 1.)
            m, _ = fit(p, mode, *hp, steps=0)
            l0, _ = fit(p, mode, *hp, hidden=False, steps=0)
            assert_allclose(m.reconstruct(), mode, atol=1.e-12)
            assert_allclose(l0.reconstruct(), mode, atol=1.e-12)
            self.assertLessEqual(m.objective, l0.objective + 1.e-12)
            if np.array_equal(mode, np.eye(4)):
                self.assertEqual(np.linalg.matrix_rank(m.W1), 2)
                self.assertEqual(np.linalg.matrix_rank(l0.W1), 4)
                self.assertLess(first_cost(m, hp), first_cost(l0, hp))

    def test_observed_control_against_random_feasible_maps(self):
        p, q = self.problem(7, 5)
        hp = (.12, .8, .5)
        m, _ = fit(p, q, *hp, hidden=False, steps=0)
        rng = np.random.default_rng(7699)
        for _ in range(20):
            z = np.eye(5) + .2*rng.normal(size=(5, 5))
            b = q @ np.linalg.inv(z)
            cost = .06*np.sum((b-q)**2) + .8*np.linalg.norm(z, "nuc") + .25*np.sum(b*b)
            self.assertLess(first_cost(m, hp), cost)

    def test_population_matches_simulation(self):
        rng = np.random.default_rng(7999)
        n = 60000
        x = rng.normal(size=(n, 2))
        truth = np.array([[1.], [.5]])
        observed = (x @ truth).ravel() + .1*rng.normal(size=n) > 0
        pos = observed.sum()
        for w in (np.array([[1.], [-.5]]), -truth, np.zeros_like(truth)):
            scores = (x @ w).ravel()
            auc = (rankdata(scores)[observed].sum()-pos*(pos+1)/2)/(pos*(n-pos))
            est = np.mean((scores >= 0) != observed), auc
            assert_allclose(population(w, truth), est, atol=.008)

    def test_rank_stress(self):
        hp = (.02, .13, .4)
        for d, t in ((12, 5), (4, 11), (3, 3)):
            p, q = self.problem(d, t)
            cap = (min(d, t)+1)//2
            for hidden in (True, False):
                m, _ = fit(p, q, *hp, half_rank=True, steps=0, hidden=hidden)
                self.assertLessEqual(np.linalg.matrix_rank(m.W1), cap)
                self.assertEqual(np.linalg.matrix_rank(m.W), min(d,t) if hidden else cap)
                self.assertAlmostEqual(m.objective, direct(m, p, *hp, 1.), places=10)
                assert_allclose(m.reconstruct(), m.W, atol=1.e-11)
                if hidden:
                    assert_allclose(m.W, q)
        with self.assertRaises(ValueError):
            fit(p, q, *hp, depth=1, half_rank=True)

    def test_errors(self):
        p, q = self.problem(5, 2)
        for kw in ({"steps": -1}, {"rate": np.inf}, {"depth": 3}, {"phi": 0.}):
            with self.assertRaises(ValueError):
                fit(p, q, .1, 1., 1., **kw)
        with self.assertRaises(ValueError):
            fit(p, q.T, .1, 1., 1.)

    def test_stress_and_school_records(self):
        root = RESULTS
        with (root/"spectral_school.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r["seed"]) for r in rows], list(range(340, 360)))
        for r in rows:
            self.assertEqual(int(r["paired_rank"]), 9)
            self.assertEqual(int(r["observed_rank"]), 18)
            self.assertLess(float(r["paired_penalty"]), float(r["observed_penalty"]))
        with (root/"spectral_stress.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 240)
        for r in rows:
            if int(r["half_rank"]):
                self.assertEqual(int(r["first_rank"]), 10)
                self.assertEqual(int(r["output_rank"]), 20 if int(r["hidden"]) else 10)
            self.assertLessEqual(float(r["objective"]), float(r["initial"]))

    def test_records(self):
        root = RESULTS
        self.assertEqual(select(root/"spectral_dev.csv"), RATES_SELECTED)
        with (root/"spectral_synthetic.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), len(CONFIRM)*(len(ARMS)+2))
        for name in ["start", "v5", *ARMS]:
            rows = [r for r in records if r["model"] == name]
            self.assertEqual([int(r["seed"]) for r in rows], list(CONFIRM))
            if name == "pHTEMTL":
                for r in rows:
                    self.assertLess(float(r["paired_penalty"]), float(r["observed_penalty"]))
                    self.assertAlmostEqual(float(r["objective"]), float(r["paired_objective"]))
                    self.assertLess(int(r["paired_rank"]), int(r["observed_rank"]))


if __name__ == "__main__":
    unittest.main()
