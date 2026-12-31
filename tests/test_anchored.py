"""Check graph symmetry, the orthogonal split, controls and objective accounting."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.synthetic.anchored import (BETA, GAMMA, LAM, SCHEDULE, directions, graph_adjustment,
                      matched_norm, membership, prepare, progressive, shallow)
from experiments.synthetic.subspace import cosine


class AnchoredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(46)
        x = rng.normal(size=(6, 65, 36))
        weights = rng.normal(size=(6, 36))
        weights[0] = .85*weights[1] + .15*weights[0]
        y = np.sign(x @ weights[..., None])[..., 0]
        cls.training = x, y
        cls.prepared = prepare(cls.training)

    def test_partition_and_precision(self):
        _, w, _, _, _, _, _ = self.prepared
        original = cosine(w)
        blocks = membership(original, 1.)
        assert_allclose(np.diag(blocks), 1.)
        assert_allclose(blocks, blocks.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(blocks).min(), -1e-10)
        cov, shift = graph_adjustment(w, w, original)
        assert_allclose(shift, shift.T, atol=1e-12)
        assert_allclose(np.diag(shift), 0.)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0.)

    def test_caps_and_span(self):
        _, w, _, pinv, _, _, _ = self.prepared
        tangent, normal = directions(self.prepared)
        self.assertLessEqual(np.linalg.norm(tangent), SCHEDULE[1]*np.linalg.norm(w)+1.e-12)
        self.assertLessEqual(np.linalg.norm(normal), SCHEDULE[2]*np.linalg.norm(w)+1.e-12)
        assert_allclose(w.T @ normal, 0., atol=1e-10)
        assert_allclose(w @ (pinv @ tangent), tangent, atol=1e-10)
        assert_allclose(matched_norm(np.zeros_like(w), w), 0.)

    def test_objectives_and_ablation(self):
        loss, w, _, pinv, _, _, _ = self.prepared
        tangent, normal = directions(self.prepared)
        args = loss, w, pinv, tangent, normal, SCHEDULE[-1]
        control, trace = progressive(*args, hidden=False)
        assert_allclose(control.L, 0.)
        for model, history in [progressive(*args), (control, trace),
                               shallow(loss, w, tangent+normal, SCHEDULE[-1])]:
            self.assertTrue(np.all(np.diff(history) <= 0.))
            assert_allclose(model.reconstruct(), model.W, atol=1.e-11)
            base = model.W1
            value = loss(model.W)[0] + .5*BETA*np.sum(base*base)
            for z, l in zip(model.Z, model.L):
                mapped = base @ z + l @ base
                value += .5*LAM*np.sum((base-mapped)**2)
                value += GAMMA*(np.linalg.norm(z, "nuc") + np.linalg.norm(l, "nuc"))
                base = mapped
            assert_allclose(value, model.objective, atol=1.e-11)

    def test_permutation_and_label_signs(self):
        x, y = self.training
        order = np.array([2, 4, 1, 3, 0, 5])
        signs = np.array([1., -1., -1., 1., 1., -1.])
        other = prepare((x[order], signs[:, None]*y[order]))
        for a, b in zip(directions(self.prepared), directions(other)):
            assert_allclose(b, a[:, order]*signs, rtol=1e-7, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
