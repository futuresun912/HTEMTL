"""Numerical checks for the optional accelerated two-sided transfer."""
from contextlib import redirect_stdout
from io import StringIO
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.synthetic.bilateral import _polar_start, fit, lift, prepare
from htemtl.model import PreparedTasks
from experiments.synthetic.polar_study import read, report_replay


class PolarTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(47)
        self.p = self.rng.normal(size=(15, 5))
        self.q = self.rng.normal(size=self.p.shape)

    def test_seed_certificate(self):
        for width in (1, 4, 8):
            a, r = self.rng.normal(size=(2, width, width))
            s = np.geomspace(1., .02, width)
            tau = 3.
            d, cost, lower, x, y = _polar_start(a, r, s, tau)
            assert_allclose(d[:width]*s, a)
            assert_allclose(d[width:], r)
            self.assertAlmostEqual(cost, np.linalg.norm(d, 'nuc'))
            scale = cost/lower
            h = (y-d)/(tau*scale)
            first = h[:width]/s
            assert_allclose(x/(tau*scale), s[:, None]*first, atol=1.e-12)
            self.assertLessEqual(np.linalg.norm(h, 2), 1.+1.e-12)
            self.assertLessEqual(np.linalg.norm(s[:, None]*first, 2), 1.+1.e-12)
            self.assertAlmostEqual(lower, np.sum(a*first)+np.sum(r*h[width:]))

    def test_scaled_isometry(self):
        p = 3.*np.linalg.qr(self.p)[0]
        for q in (self.q, self.q[:, :1] @ np.ones((1, 5)), 0.*self.q):
            result = lift(p, q, accelerated=True)
            self.assertEqual(result.iterations, 0)
            self.assertAlmostEqual(result.cost, np.linalg.norm(q, "nuc")/3.)
            self.assertAlmostEqual(result.cost, result.bound)
            assert_allclose(p @ result.z+result.left @ p, q, atol=1.e-12)

    def test_checkpoints_and_duality(self):
        for p, q in ((self.p, self.q), (self.p[:5], self.q[:5]),
                     (self.p, 2.*self.p), (self.p, self.q[:, :1] @ np.ones((1, 5)))):
            ref = lift(p, q, iterations=64)
            best, lower = np.inf, 0.
            for budget in (0, 8, 16, 24, 31):
                a = lift(p, q, accelerated=True, iterations=budget)
                assert_allclose(p @ a.z + a.left @ p, q, atol=1.e-11)
                direct = np.linalg.norm(a.z, 'nuc')+np.linalg.norm(a.left.dense(), 'nuc')
                self.assertAlmostEqual(a.cost, direct, places=10)
                self.assertLessEqual(a.cost, best+1.e-11)
                self.assertGreaterEqual(a.bound, lower-1.e-11)
                self.assertLessEqual(max(a.bound, ref.bound), min(a.cost, ref.cost)+1.e-11)
                best, lower = a.cost, a.bound

    def test_orthogonal_change_of_basis(self):
        f = np.linalg.qr(self.rng.normal(size=(15, 15)))[0]
        t = np.linalg.qr(self.rng.normal(size=(5, 5)))[0]
        a = lift(self.p, self.q, accelerated=True)
        b = lift(f @ self.p @ t, f @ self.q @ t, accelerated=True)
        assert_allclose(t.T @ a.z @ t, b.z, atol=1.e-10)
        assert_allclose(f @ a.left.dense() @ f.T, b.left.dense(), atol=1.e-10)
        self.assertAlmostEqual(a.bound, b.bound, places=10)

    def test_zero_budget_and_observed_control(self):
        for kwargs in ({"iterations": 0}, {"hidden": False}):
            a = lift(self.p, self.q, **kwargs)
            b = lift(self.p, self.q, accelerated=True, **kwargs)
            assert_allclose(a.z, b.z)
            assert_allclose(a.left.dense(), b.left.dense())
            self.assertEqual((a.cost, a.bound), (b.cost, b.bound))

    def test_refresh_and_objective(self):
        x = self.rng.normal(size=(5, 22, 15))
        y = np.sign((x @ self.q.T[..., None])[..., 0])
        tr = x, y
        task, p, q = prepare(tr, refresh=True)
        _, old_p, old_q = prepare(tr)
        np.testing.assert_array_equal(old_p, p)
        self.assertGreater(np.linalg.norm(q-old_q), 1.e-6)
        for hidden in (False, True):
            model, trace, _, _ = fit(task, p, q, hidden=hidden, accelerated=True,
                                     rate=10., steps=4)
            self.assertTrue(np.all(np.diff(trace) < 0.))
            assert_allclose(model.reconstruct(), model.W, atol=1.e-11)
            w = model.W1
            value = task.loss(model.W)[0] + .5*.00015*np.sum(w*w)
            for z, left in zip(model.Z, model.L):
                z = z if isinstance(z, np.ndarray) else z.dense()
                left = left.dense()
                v = w @ z + left @ w
                value += .5*.00005*np.sum((w-v)**2)
                value += .0014*(np.linalg.norm(z, "nuc")+np.linalg.norm(left, "nuc"))
                w = v
            self.assertAlmostEqual(value, model.objective, places=10)

    def test_irregular_signed_batches(self):
        x = [self.rng.normal(size=(n, 15))[:, ::-1] for n in (10, 9, 10, 8, 9)]
        y = [self.rng.integers(2, size=len(a)) for a in x]
        task = PreparedTasks(x, y)
        for idx, signed, _ in task.loss.batches:
            expected = np.stack([x[i]*(1.-2.*y[i][:, None]) for i in idx])
            np.testing.assert_array_equal(expected, signed)
            for i in idx:
                x[i][:] = 0.
            np.testing.assert_array_equal(expected, signed)

    def test_timing_archive(self):
        folder = RESULTS
        with redirect_stdout(StringIO()):
            report_replay(folder/"polar_time.csv", folder/"polar.csv")

    def test_confirmation_archive(self):
        data = read((RESULTS / "polar.csv"))
        for arm, steps in (("v8", 24), ("polar6", 6), ("polar12", 12), ("polar24", 24)):
            for row in data[arm].values():
                self.assertEqual(row["iterations"], steps)


if __name__ == "__main__":
    unittest.main()
