"""One-step profile, preconditioner, grid and matched experiment checks."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from htemtl.model import PreparedTasks, SharedTasks
from htemtl.spectral_pair import _profile, fit
from htemtl.spectral_step import DirectStep
from experiments.synthetic.spectral_step_study import CHOICE, DEV, SEEDS, _archive, ARMS, select, settings
from experiments.synthetic.transport import nuclear


class StepTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(809)
        self.x = [rng.normal(size=(i, 9)) for i in (13, 13, 16, 12)]
        self.y = [np.sign(x[:, 2]) for x in self.x]
        self.q = rng.normal(size=(9, 4))
        self.p = PreparedTasks(self.x, self.y)
        self.hp = settings(CHOICE)
        self.par = self.hp["lam"], self.hp["gamma"], self.hp["beta"]

    def test_profile_and_reconstruction(self):
        instance = DirectStep(self.p, self.q)
        for hidden in (True, False):
            model, trace, radius = instance.fit(**self.hp, hidden=hidden)
            self.assertGreater(radius, 0.)
            self.assertLess(trace[1], trace[0])
            assert_allclose(model.reconstruct(), model.W, atol=1.e-12)
            if not hidden:
                for l in model.L:
                    assert_array_equal(l.dense(), 0.)
            lam, gamma, beta = self.par
            cost = self.p.loss(model.W)[0] + .5*beta*np.sum(model.W1**2)
            for z, l, w in zip(model.Z, model.L, (model.W1, model.W), strict=True):
                cost += .5*lam*np.sum((w-w@z-l@w)**2) + gamma*(nuclear(z)+nuclear(l))
            assert_allclose(trace[-1], cost, atol=1.e-12)
            start = fit(self.p, self.q, *self.par, hidden=hidden, steps=0)[0]
            assert_allclose(trace[0], start.objective, atol=1.e-12)

    def test_euclidean_update(self):
        for hidden in (True, False):
            _, extra, _ = _profile(self.q, *self.par, 2, hidden, 1.)
            grad = self.p.loss(self.q)[1]+extra
            rate = .07*np.linalg.norm(self.q)/np.linalg.norm(grad)
            ref, t = fit(self.p, self.q, *self.par, hidden=hidden, rate=rate)
            model, trace, _ = DirectStep(self.p, self.q).fit(
                *self.par, hidden=hidden, radius=.07, damping=1., safeguard=False)
            assert_allclose(trace, t, atol=1.e-12)
            assert_allclose(ref.W, model.W, atol=1.e-12)

    def test_safeguard_and_off_diagonal(self):
        path = DirectStep(self.p, self.q)
        diag = 100*np.ones(4)
        candidate = path._trial(diag, 4., .4, True)
        u, _, vt = np.linalg.svd(self.q, full_matrices=False)
        s = np.diag(u.T @ candidate @ vt.T)
        assert_allclose(s, 0., atol=1.e-12)
        self.assertGreater(np.linalg.norm(candidate-u @ (u.T @ candidate)), 0.)

    def test_chunked_sweep(self):
        original = self.q.copy()
        for problem in (self.p, PreparedTasks(self.x, self.y, regression=True),
                        SharedTasks(self.x[0], np.tile(self.y[0][:, None], (1, 4)))):
            for hidden in (True, False):
                instance = DirectStep(problem, self.q)
                grid = [(*self.par, r, d) for d in (1., .1) for r in (.03, .1, 32., 1.e9)]
                expected = [instance.fit(*self.par, radius=r, damping=d, hidden=hidden)
                            for *_, r, d in grid]
                actual = instance.sweep(iter(grid), hidden=hidden, batch_size=3)
                for (m, t, u), (m2, t2, u2) in zip(expected, actual, strict=True):
                    self.assertEqual(u, u2)
                    assert_allclose(t, t2, atol=1.e-12)
                    assert_array_equal(m.W, m2.W)
        assert_array_equal(original, self.q)

    def test_inputs_and_snapshot(self):
        path = DirectStep(self.p, self.q)
        w = path.fit(**self.hp)[0].W.copy()
        self.q[:] = 0.
        assert_array_equal(path.fit(**self.hp)[0].W, w)
        for z in (self.q, self.q.T, self.q+np.nan, self.q+1j):
            with self.assertRaises(ValueError):
                DirectStep(self.p, z)
        for k, v in (("damping", 0.), ("damping", 1.1), ("lam", -1.), ("radius", np.inf)):
            with self.assertRaises(ValueError):
                path.fit(**dict(self.hp, **{k: v}))
        with self.assertRaises(ValueError):
            list(path.sweep([], batch_size=0))

    def test_matching_and_validation(self):
        folder = RESULTS
        self.assertFalse(set(DEV).intersection(SEEDS))
        self.assertEqual(select(folder/"spectral_step_dev.csv"), (CHOICE,)*3)
        data = _archive(folder/"spectral_step.csv", SEEDS, ARMS)
        for seed in SEEDS:
            for arm in ("observed", "hidden"):
                row = data[seed, arm]
                self.assertEqual(row["steps"], 1)
                self.assertAlmostEqual(row["initial"], data[seed, "free_"+arm]["initial"])
                self.assertLess(row["objective"], row["initial"])
            self.assertLessEqual(data[seed, "hidden"]["objective"],
                                 data[seed, "hidden"]["fixed_observed"]+1.e-10)
