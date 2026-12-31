import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import PreparedTasks, _envelope
from experiments.school.school_centered import WithinSchool
from experiments.school.school_rank_one import _objective, _penalty, first_order, fit_rank_one
from experiments.school.school_rank_one import weighted_tasks


class RankOneTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(614)
        self.start = np.array([.3, -.8, .4, -.1])
        self.x = [self.rng.normal(size=(n, 4)) for n in (27, 19, 43, 32, 29, 24)]
        self.y = [a @ self.start + .1*self.rng.normal(size=len(a)) for a in self.x]
        self.problem = PreparedTasks(self.x, self.y, regression=True)
        self.hp = (1.25, .2, .03)

    def test_root_and_gradient(self):
        a, g, b = self.hp
        for s in np.logspace(-6., 6., 11):
            x = _penalty(s, *self.hp)[2]
            assert_allclose((a+b)*x, a*s+g*s/x**2, rtol=1.e-12)
        z = self.rng.normal(size=10)
        for scale in (1., .1):
            x = z*scale
            def value(t):
                return _objective(t, self.problem.loss, self.hp)[0]
            _, grad = _objective(x, self.problem.loss, self.hp)
            approx = [(value(x+v)-value(x-v))/2.e-6 for v in np.eye(len(x))*1.e-6]
            assert_allclose(grad, approx, atol=1.e-8, rtol=1.e-6)

    def test_lift_and_unrestricted_residual(self):
        lam, gamma, beta = self.hp
        predictions = []
        for hidden in (False, True):
            m = fit_rank_one(self.problem, self.start, *self.hp, hidden=hidden)
            predictions.append(m.W)
            assert_allclose(m.W, m.reconstruct(), atol=1.e-12)
            z, ell = m.Z[0].dense(), m.L[0].dense()
            if not hidden:
                assert_allclose(ell, 0.)
            cost, grad = self.problem.loss(m.W)
            end, de = _envelope(m.W, lam, gamma)
            diff = m.W - m.W1
            direct = cost + end + .5*lam*np.sum(diff**2) + .5*beta*np.sum(m.W1**2)
            direct += gamma*(np.linalg.norm(z, "nuc") + np.linalg.norm(ell, "nuc"))
            self.assertAlmostEqual(m.objective, direct, places=10)
            h = grad + de + lam*diff
            db = h @ z.T + ell.T @ h - lam*diff + beta*m.W1
            dz = m.W1.T @ h + gamma*z/np.linalg.norm(z)
            dl = h @ m.W1.T + gamma*ell/np.linalg.norm(ell) if hidden else 0.
            expected = np.sqrt(np.sum(db**2)+np.sum(dz**2)+np.sum(dl**2))
            check = first_order(self.problem, m, *self.hp, hidden=hidden)
            self.assertAlmostEqual(check, expected, places=11)
            self.assertLess(check, 1.e-4)
            with self.assertRaises(ValueError):
                first_order(self.problem, m, *self.hp, hidden=not hidden)
        assert_allclose(*predictions, atol=1.e-12)

    def test_weighted_loss(self):
        data = WithinSchool(self.x, self.y)
        for power in (0., .5, 1.):
            p = weighted_tasks((self.x, self.y), data, power)
            w = self.rng.normal(size=p.loss.shape)
            sl, offset = data.raw_parameters(w)
            errors = [a @ v + c - y for a, v, c, y in zip(self.x, sl.T, offset, self.y)]
            weights = np.array(list(map(len, errors)))**power
            mse = np.array([np.mean(r*r) for r in errors])
            self.assertAlmostEqual(p.loss(w)[0], .5*weights @ mse/weights.mean()/data.sy**2)
            if not power:
                assert_allclose(p.loss(w)[1], data.tasks.loss(w)[1], atol=1.e-12)
        with self.assertRaises(ValueError):
            weighted_tasks((self.x, self.y), data, -1.)

    def test_invalid_and_zero(self):
        for start in (np.zeros(4), np.ones(3), [1., 2., 3., np.nan], np.ones(4)*1j):
            with self.assertRaises(ValueError):
                fit_rank_one(self.problem, start)
        with self.assertRaises(ValueError):
            fit_rank_one(self.problem, self.start, gamma=0.)
        p = PreparedTasks(self.x, [y*0 for y in self.y], regression=True)
        m = fit_rank_one(p, self.start)
        assert_allclose(m.W, 0.)
        assert_allclose(m.reconstruct(), 0.)
        self.assertEqual(m.objective, 0.)
        with self.assertRaises(ValueError):
            first_order(p, m)

    def test_school_raw_parameters(self):
        from experiments.school.school_offsets import offset_adjustment
        from experiments.school.school_rank_one import fit_school
        data = WithinSchool(self.x, self.y)
        for power in (0., .5):
            trained, w, b = fit_school(self.x, self.y, power=power)
            ref = fit_rank_one(weighted_tasks((self.x, self.y), data, power),
                               data.pooled(.001)[:, 0])
            expected, intercept = data.raw_parameters(ref.W)
            assert_allclose(trained.reconstruct(), trained.W, atol=1.e-10)
            assert_allclose(w, expected, atol=1.e-9)
            assert_allclose(b, intercept + offset_adjustment((self.x, self.y), data), atol=1.e-9)

    def test_weighted_snapshot_and_composition(self):
        weights = np.arange(1., len(self.x)+1)
        times = self.problem.reweighted(weights)
        nested = times.reweighted(1./weights)
        w = self.rng.normal(size=self.problem.loss.shape)
        for a, b in zip(nested.loss(w), self.problem.loss(w)):
            assert_allclose(a, b, atol=1.e-12)
        expected = times.stl()
        weights[:] = 1000.
        self.problem.loss.gram[:] = 0
        assert_allclose(expected, times.stl())

    def test_weighted_errors(self):
        from htemtl.model import SharedTasks
        for w in [np.zeros(6), np.ones(5), np.inf*np.ones(6),
                  np.ones((6, 1)), 1j*np.ones(6), np.full(6, 1.e308)]:
            with self.assertRaises(ValueError):
                self.problem.reweighted(w)
        with self.assertRaises(ValueError):
            PreparedTasks(self.x, [y > 0 for y in self.y]).reweighted(np.ones(6))
        with self.assertRaises(ValueError):
            SharedTasks(self.x[0], self.y[0][:, None], regression=True).reweighted([1.])
