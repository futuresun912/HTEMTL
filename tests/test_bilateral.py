"""Conditional transfer, objective checks and paired study invariants."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.synthetic.bilateral import _posterior, fit, lift, prepare
from experiments.synthetic.bilateral_study import ARMS, CONFIRM, select
from htemtl.model import PreparedTasks
from experiments.synthetic.refine import posterior


class BilateralTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(515)
        self.p = self.rng.normal(size=(12, 4))
        self.q = self.rng.normal(size=self.p.shape)

    def test_feasibility_and_duality(self):
        for p, q in [(self.p, self.q), (self.p[:4], self.q[:4]),
                     (self.p, self.p @ self.rng.normal(size=(4, 4))),
                     (self.p, np.zeros_like(self.p)),
                     (self.p[:, :1], self.q[:, :1])]:
            upper, lower = np.inf, 0.
            for it in (0, 3, 24, 100):
                a = lift(p, q, iterations=it)
                assert_allclose(p @ a.z + a.left @ p, q, atol=1.e-11)
                direct = np.linalg.norm(a.z, 'nuc')+np.linalg.norm(a.left.dense(), 'nuc')
                self.assertAlmostEqual(a.cost, direct, places=10)
                self.assertLessEqual(a.cost, upper+1.e-11)
                self.assertGreaterEqual(a.bound, lower-1.e-11)
                self.assertLessEqual(a.bound, a.cost+1.e-11)
                upper, lower = a.cost, a.bound
            obs = lift(p, q, hidden=False)
            assert_allclose(obs.z, np.linalg.lstsq(p, q, rcond=None)[0], atol=1.e-12)
            assert_allclose(obs.left.dense(), 0.)

    def test_isometry_known_optimum(self):
        # For P'P=I, triangle inequality gives a lower bound ||Q||*.
        # L=Q P', Z=0 attains it.
        p = np.linalg.qr(self.p)[0]
        answer = np.linalg.norm(self.q, "nuc")
        a = lift(p, self.q, iterations=500)
        self.assertLessEqual(a.bound, answer+1.e-10)
        self.assertGreaterEqual(a.cost, answer-1.e-10)
        self.assertLess(a.cost-a.bound, answer*.001)
        self.assertLess(a.cost, lift(p, self.q, iterations=0).cost)

    def test_equivariance(self):
        f = np.linalg.qr(self.rng.normal(size=(12, 12)))[0]
        t = np.linalg.qr(self.rng.normal(size=(4, 4)))[0]
        a = lift(self.p, self.q)
        b = lift(f @ self.p @ t, f @ self.q @ t)
        assert_allclose(t.T @ a.z @ t, b.z, atol=1.e-11)
        assert_allclose(f @ a.left.dense() @ f.T, b.left.dense(), atol=1.e-11)
        self.assertAlmostEqual(a.bound, b.bound, places=10)

    def test_actual_objective(self):
        x = self.rng.normal(size=(4, 30, 12))
        for regression in (True, False):
            y = (x @ self.q.T[..., None])[..., 0]
            task = PreparedTasks(x, y if regression else np.sign(y), regression)
            for hidden in (False, True):
                m, trace, _, _ = fit(task, self.p, self.q, .2, .04, .01, hidden=hidden,
                                     steps=5, rate=50.)
                self.assertTrue(np.all(np.diff(trace) < 0.))
                self.assertEqual(m.nit, len(trace)-1)
                assert_allclose(m.reconstruct(), m.W, atol=1.e-12)
                w = m.W1
                value = task.loss(m.W)[0]+.005*np.sum(w*w)
                for z, l in zip(m.Z, m.L):
                    z = z.dense() if hasattr(z, 'dense') else z
                    l = l.dense()
                    if not hidden:
                        assert_allclose(l, 0.)
                    out = w @ z + l @ w
                    value += (.1*np.sum((w-out)**2)
                              + .04*(np.linalg.norm(z, 'nuc')+np.linalg.norm(l, 'nuc')))
                    w = out
                self.assertAlmostEqual(value, m.objective, places=10)

    def test_mixed_precision(self):
        x = self.rng.normal(size=(4, 30, 12))
        y = np.sign((x @ self.q.T[..., None])[..., 0])
        cov = np.eye(4)*.9+.1
        actual = _posterior((x/np.sqrt(12)).astype('f'), y, cov, 12, .15)
        expected = posterior((x, y), cov, sigma=.15, steps=12)
        assert_allclose(actual, expected, atol=2.e-5)
        p, base, target = prepare((x, y))
        self.assertEqual(p.loss.shape, base.shape)
        self.assertEqual(target.shape, base.shape)

    def test_reject(self):
        for p in (self.p.T, self.p*0., self.p*np.nan, self.p+1j, self.p[:-1]):
            with self.assertRaises(ValueError):
                lift(p, self.q)
        with self.assertRaises(ValueError):
            lift(self.p, self.q.T)
        with self.assertRaises(ValueError):
            lift(self.p, self.q, iterations=-1)
        with self.assertRaises(ValueError):
            prepare((self.p, self.q))

    def test_archive(self):
        root = RESULTS
        self.assertEqual(select(root/"bilateral_dev.csv"), ((1.6, .15), (1.8, .2, 4.)))
        with (root/"bilateral.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(CONFIRM)*len(ARMS))
        table = {(int(r['seed']), r['model']): r for r in rows}
        for s in CONFIRM:
            for name in ARMS:
                r = table[s, name]
                self.assertTrue(all(0. <= float(r[k]) <= 1. for k in
                                    ('er', 'auc', 'population_er', 'population_auc')))
                if r["objective"]:
                    self.assertLessEqual(float(r["objective"]), float(r["initial"]))
            a, b = table[s, "bilateral"], table[s, "observed"]
            self.assertEqual(a["initial"], b["initial"])
            self.assertLess(float(a["relative_mismatch"]), 1.e-10)
            self.assertLessEqual(float(a["lower_bound"]), float(a["proposed_cost"]))
            self.assertLessEqual(float(a["proposed_cost"]),
                                 float(table[s, "residual"]["proposed_cost"]))


if __name__ == "__main__":
    unittest.main()
