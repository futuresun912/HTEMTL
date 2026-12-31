"""Tests for fixed-start, coupled updates and exact objective accounting."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from htemtl.model import PreparedTasks
from experiments.synthetic.task_updates import (BETA, GAMMA, LAM, backtrack, curvature, partial_weights,
                          progressive, shallow, split_direction)


class UpdateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(306)
        self.x = [rng.normal(size=(n, 12)) for n in (20, 30, 25, 20)]
        self.y = [np.sign(x[:, 0] + rng.normal(size=len(x))) for x in self.x]
        self.problem = PreparedTasks(self.x, self.y)
        self.w = self.problem.stl()
        self.loss = self.problem.loss
        self.mixing = partial_weights(self.w)
        self.inverse = curvature(self.loss, self.w)
        self.args = self.loss, self.w, self.mixing, self.inverse, 1.5

    def test_span(self):
        d = np.random.default_rng(16).normal(size=self.w.shape)
        dz, dl = split_direction(self.w, d)
        assert_allclose(self.w @ dz + dl @ self.w, d, atol=1e-11)
        assert_allclose(self.w.T @ dl, 0., atol=1e-11)
        with self.assertRaises(ValueError):
            split_direction(np.zeros_like(d), d)

    def test_objectives(self):
        for model, trace in [shallow(*self.args), progressive(*self.args),
                             progressive(*self.args, hidden=False)]:
            self.assertTrue(np.all(np.diff(trace) <= 0))
            value = self.loss(model.W)[0] + .5 * BETA * np.sum(model.W1**2)
            w = model.W1
            for i, (z, l) in enumerate(zip(model.Z, model.L)):
                if i == len(model.Z)-1:
                    assert_allclose(model.W, w, atol=1e-11)
                mapped = w @ z + l @ w
                value += .5 * LAM * np.sum((w-mapped)**2)
                value += GAMMA * (np.linalg.norm(z, 'nuc') + np.linalg.norm(l, 'nuc'))
                w = mapped
            assert_allclose(value, model.objective, atol=1e-11)
            self.assertFalse(model.converged)
        ablated = progressive(*self.args, hidden=False)[0]
        assert_allclose(ablated.L, 0.)
        self.assertEqual(backtrack(3., lambda s: 3.+s), (0., 3.))

    def test_curvature_and_task_signs(self):
        assert_allclose(np.trace(self.inverse, axis1=1, axis2=2), 12.)
        self.assertGreater(np.min(np.linalg.eigvalsh(self.inverse)), 0.)
        assert_allclose(np.diag(self.mixing), 0.)
        signs = np.array([-1., 1., -1., 1.])
        reverse = PreparedTasks(self.x, [s*y for s, y in zip(signs, self.y)])
        w = self.w*signs
        inv = curvature(reverse.loss, w)
        a = progressive(*self.args)[0]
        b = progressive(reverse.loss, w, partial_weights(w), inv, 1.5)[0]
        assert_allclose(b.W, a.W*signs, atol=1e-11)
        self.assertRaises(ValueError, curvature,
                          PreparedTasks(self.x, self.y, regression=True).loss, w)


if __name__ == '__main__':
    unittest.main()
