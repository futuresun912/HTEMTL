"""SpectralRay projection, factor cost, controls and experiment integrity."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from htemtl.model import PreparedTasks, SharedTasks
from htemtl.spectral_pair import _profile
from htemtl.spectral_ray import SpectralRay
from experiments.synthetic.spectral_ray_study import DEV, GRID, PAR, SEEDS, TIMING, selection
from experiments.synthetic.transport import nuclear


class RayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(519)
        self.x = [rng.normal(size=(n, 7)) for n in (13, 13, 12, 12, 15)]
        self.y = [np.sign(x[:, 0]) for x in self.x]
        self.q = rng.normal(size=(7, 5))
        self.p = PreparedTasks(self.x, self.y)
        self.ray = SpectralRay(self.p, self.q)

    def test_projected_gradient(self):
        u, s, vt = np.linalg.svd(self.q, full_matrices=False)
        for hidden in (True, False):
            model, trace, radius = self.ray.fit(*PAR, hidden=hidden, radius=.04)
            self.assertGreater(radius, 0.)
            self.assertLess(trace[1], trace[0])
            _, extra, _ = _profile(self.q, *PAR, 2, hidden, 1.)
            grad = self.p.loss(self.q)[1] + extra
            direction = np.sqrt(s)*np.diag(u.T @ grad @ vt.T)
            lengths = np.maximum(s - radius*np.linalg.norm(s)*direction/np.linalg.norm(direction), 0.)
            assert_allclose(model.W, (u*lengths) @ vt, atol=1.e-12)
            assert_allclose(model.reconstruct(), model.W, atol=1.e-12)
            lam, gamma, beta = PAR
            value = self.p.loss(model.W)[0] + .5*beta*np.sum(model.W1**2)
            for z, l, w in zip(model.Z, model.L, (model.W1, model.W), strict=True):
                if not hidden:
                    assert_array_equal(l.dense(), 0.)
                value += .5*lam*np.sum((w-w@z-l@w)**2) + gamma*(nuclear(z)+nuclear(l))
            assert_allclose(model.objective, value, atol=1.e-11)
            self.assertEqual(model.objective, trace[-1])

    def test_crossings_and_zero_modes(self):
        values = np.array([2., 3., 0., .5, 4.])
        u, _, vt = np.linalg.svd(self.q, full_matrices=False)
        w = (u*values) @ vt
        for hidden in (True, False):
            reg, state = self.ray._state(values, *PAR, hidden)
            a, s, v, layer, _ = state
            assert_array_equal(s, np.sort(values)[::-1])
            assert_allclose((a*s)@v.T, w, atol=1.e-12)
            p, z, l = layer.maps(a, s, v)
            assert_allclose(p @ z + l @ p, w, atol=1.e-12)
            self.assertAlmostEqual(_profile(w, *PAR, 2, hidden, 1.)[0], reg, places=8)

    def test_scalar_batched_and_backtracking(self):
        runs = [self.p, PreparedTasks(self.x, self.y, regression=True),
                SharedTasks(self.x[0], np.tile(self.y[0][:, None], (1, 5)))]
        for problem in runs:
            for hidden in (True, False):
                ray = SpectralRay(problem, self.q)
                grid = [*GRID, 1., 32., 1.e10]
                separate = [ray.fit(*PAR, radius=r, hidden=hidden) for r in grid]
                batch = ray.sweep(*PAR, iter(grid), hidden=hidden)
                for (m, a, r), (n, b, s) in zip(separate, batch, strict=True):
                    self.assertEqual(r, s)
                    assert_array_equal(m.W, n.W)
                    assert_allclose(a, b, atol=1.e-12)
                    self.assertTrue(np.all(np.diff(a) < 0.))

    def test_input_validation_and_snapshot(self):
        saved = self.ray.fit(*PAR, radius=.1)[0].W.copy()
        self.q[:] = 0.
        assert_array_equal(saved, self.ray.fit(*PAR, radius=.1)[0].W)
        with self.assertRaises(ValueError):
            SpectralRay(self.p, self.q)
        for invalid in (-1, np.inf, np.nan, 0.):
            with self.assertRaises(ValueError):
                self.ray.fit(*PAR, radius=invalid)
            with self.assertRaises(ValueError):
                self.ray.fit(invalid, *PAR[1:], radius=.1)

    def test_validation_grid(self):
        folder = RESULTS
        self.assertFalse(set(DEV) & (set(SEEDS) | set(TIMING)))
        self.assertFalse(set(SEEDS) & set(TIMING))
        path = folder/"spectral_ray_dev.csv"
        self.assertTrue(all(r in GRID for r in selection(path)))
        with TemporaryDirectory() as root:
            partial = Path(root)/"partial.csv"
            partial.write_text(path.read_text().rsplit("\n", 2)[0])
            with self.assertRaises(ValueError):
                selection(partial)

    def test_observed_control_and_rejection(self):
        # Regression with zero target and a tiny penalty has a descent
        # direction along the start. A huge trial may collapse exactly to zero.
        # Instead use a nonzero target aligned with a larger predictor, so
        # that no supplied trial radius can decrease the loss.
        y = [a @ w for a, w in zip(self.x, (3*self.q).T)]
        p = PreparedTasks(self.x, y, regression=True)
        for h in (True, False):
            ray = SpectralRay(p, self.q)
            m, trace, r = ray.fit(1.e-4, 1.e-4, 1.e-4, radius=1.e9, hidden=h)
            self.assertEqual(len(trace), 1)
            self.assertEqual(r, 0.)
            assert_array_equal(m.W, self.q)
            assert_allclose(m.reconstruct(), self.q, atol=1.e-12)
