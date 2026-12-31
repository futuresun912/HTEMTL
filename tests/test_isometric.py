"""Optimality of the frame proposal, matched controls and archived runs."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.synthetic.bilateral import _messages, lift
from htemtl.model import PreparedTasks
from experiments.synthetic.isometric import fit, frame, prepare
from experiments.synthetic.isometric_study import read, select


class FrameTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(718)
        self.p, self.q = self.rng.normal(size=(2, 13, 4))

    def test_certificate_and_projection(self):
        # Include a singular target and an exactly orthogonal target.
        orth = np.linalg.qr(self.p, mode="complete")[0][:, 4:8]
        for q in (self.q, self.q[:, :1] @ np.ones((1, 4)), orth):
            p, result = frame(self.p, q)
            control, observed = frame(self.p, q, hidden=False)
            assert_allclose(control, p)
            assert_allclose(result.left @ p, q, atol=1.e-12)
            assert_allclose(result.z, 0.)
            assert_allclose(observed.left.dense(), 0.)
            projected = self.p @ np.linalg.lstsq(self.p, q, rcond=None)[0]
            assert_allclose(p @ observed.z, projected, atol=1.e-12)
            self.assertAlmostEqual(observed.cost, np.linalg.norm(observed.z, "nuc"))
            self.assertAlmostEqual(result.cost, np.linalg.norm(result.left.dense(), "nuc"))
            self.assertAlmostEqual(result.cost, result.bound)
            other = lift(p, q, accelerated=True)
            self.assertAlmostEqual(result.cost, other.cost)

    def test_scale_and_direction_optimality(self):
        u = np.linalg.qr(self.p)[0]
        for gamma in (1.e-12, 1., 1.e12):
            lam, beta = 1.3, .4
            p, _ = frame(self.p, self.q, lam, gamma, beta)
            c = np.linalg.norm(p)/2.
            assert_allclose(p.T @ p/c**2, np.eye(4), atol=1.e-12)
            assert_allclose(u @ (u.T @ p), p, rtol=1.e-11)
            b = np.linalg.norm(u.T @ self.q, "nuc")
            self.assertAlmostEqual(np.sum(p*self.q)/c, b)
            slope = (lam*b + gamma*np.linalg.norm(self.q, "nuc")/c**2)
            self.assertAlmostEqual(slope/(4*(lam+beta)*c), 1.)

    def test_same_span(self):
        p, lift_a = frame(self.p, self.q)
        b, lift_b = frame(self.p @ self.rng.normal(size=(4, 4)), self.q)
        assert_allclose(b, p, atol=1.e-12)
        assert_allclose(lift_a.left.dense(), lift_b.left.dense(), atol=1.e-12)

    def test_resume(self):
        x = self.rng.normal(size=(4, 14, 13)).astype("f")/np.float32(np.sqrt(13))
        y = np.sign(self.rng.normal(size=x.shape[:2]))
        cov = np.eye(4)*.9 + .1
        whole = _messages(x, y, cov, 10, .2, delay=20)
        first = _messages(x, y, cov, 4, .2, delay=20)
        split = _messages(x, y, cov, 6, .2, delay=20, state=first)
        for a, b in zip(whole, split):
            assert_allclose(a, b, atol=1.e-12)

    def test_objective(self):
        x = self.rng.normal(size=(4, 40, 13))
        y = np.sign((x @ self.q.T[..., None])[..., 0])
        for regression in (False, True):
            prepared = ((PreparedTasks(x, y, True), self.p, self.q)
                        if regression else prepare((x, y)))
            for hidden in (True, False):
                m, trace, _, _ = fit(*prepared, .2, .04, .01, hidden=hidden,
                                     rate=40., steps=3)
                self.assertTrue(np.all(np.diff(trace) < 0.))
                assert_allclose(m.reconstruct(), m.W, atol=1.e-12)
                w = m.W1
                value = prepared[0].loss(m.W)[0] + .005*np.sum(w*w)
                for z, left in zip(m.Z, m.L):
                    z = z.dense() if hasattr(z, "dense") else z
                    left = left.dense()
                    if not hidden:
                        assert_allclose(left, 0.)
                    out = w @ z + left @ w
                    value += .1*np.sum((w-out)**2)
                    value += .04*(np.linalg.norm(z, "nuc")+np.linalg.norm(left, "nuc"))
                    w = out
                self.assertAlmostEqual(value, m.objective, places=10)

    def test_reject(self):
        for p, q in [(0.*self.p, self.q), (self.p, self.q*0.), (self.p.T, self.q.T),
                     (self.p, self.q[:-1]), (self.p+1j, self.q), (self.p, self.q*np.nan)]:
            with self.assertRaises(ValueError):
                frame(p, q)
        for gamma in (0., -1., np.nan):
            with self.assertRaises(ValueError):
                frame(self.p, self.q, gamma=gamma)

    def test_archives(self):
        root = RESULTS
        self.assertEqual(select(root/"isometric_dev.csv"), (12, .01, 1.5))
        data = read(root/"isometric.csv")
        for arm in ("polar", "frame", "warm", "observed"):
            for trial in data[arm].values():
                self.assertEqual(trial["fraction"], 1.)


if __name__ == "__main__":
    unittest.main()
