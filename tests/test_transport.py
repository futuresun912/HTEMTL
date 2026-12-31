"""Check the task-space transport, training-only proposal and HTE accounting."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from htemtl.model import _terminal
import experiments.synthetic.transport as tr


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(45)
        x = rng.normal(size=(7, 64, 30))
        w = rng.normal(size=(7, 30))
        w[4:] += 2*w[0]
        y = np.sign(x @ w[..., None])[..., 0]
        cls.training = x, y
        cls.p = tr.prepare(cls.training)

    def test_gram_and_minimal_displacement(self):
        w = self.p[3]
        group = np.arange(w.shape[1]) % 3
        mask = .8 * (group[:, None] == group[None, :]) + .2
        g = w.T @ w
        target = g*mask
        adjusted = tr.transport(w, mask)
        assert_allclose(adjusted.T @ adjusted, target, atol=1.e-10)
        assert_allclose(tr.transport(w, np.ones_like(mask)), w, atol=1.e-10)
        # Bures distance between the Grams is the least squared displacement.
        a = np.linalg.cholesky(g)
        b = np.linalg.cholesky(target)
        optimum = np.trace(g+target) - 2*np.linalg.norm(a.T @ b, "nuc")
        assert_allclose(np.sum((adjusted-w)**2), optimum, atol=1.e-10)

    def test_rank_and_label_guards(self):
        x, y = self.training
        with self.assertRaises(ValueError):
            tr.transport(np.ones((3, 2)), np.eye(2))
        with self.assertRaises(ValueError):
            tr.prepare((x, np.zeros_like(y)))

    def test_development_choices_and_single_fit(self):
        decisions = tr.selected((RESULTS / "transport_dev.csv"))
        self.assertEqual(decisions, (tr.RATIO, tr.SCHEDULE, tr.L0_SCHEDULE))
        model, _ = tr.fit(self.training)
        expected, _ = tr.solve(self.p, tr.SCHEDULE)
        assert_allclose(model.W, expected.W)
        with self.assertRaises(ValueError):
            tr.solve(self.p, tr.SCHEDULE, ratio=0.)

    def test_accounting_and_reconstruction(self):
        for deep, hidden in [(False, True), (True, True), (True, False)]:
            model, trace = tr.solve(self.p, tr.SCHEDULE, deep, hidden)
            self.assertTrue(np.all(np.diff(trace) <= 0))
            assert_allclose(model.W, model.reconstruct(), atol=1.e-10)
            w = model.W1
            value = self.p[0](model.W)[0] + .5*tr.BETA*np.sum(w*w)
            gamma = tr.LAM*tr.RATIO
            for z, op in zip(model.Z, model.L):
                l = op.dense()
                if not hidden:
                    assert_allclose(l, 0.)
                assert_allclose(tr.nuclear(op), np.linalg.norm(l, "nuc"), atol=1.e-10)
                mapped = w @ z + l @ w
                value += .5*tr.LAM*np.sum((w-mapped)**2)
                value += gamma*(np.linalg.norm(z, "nuc") + np.linalg.norm(l, "nuc"))
                w = mapped
            assert_allclose(model.objective, value, atol=1.e-10)
            assert_allclose(model.objective, trace[-1])
            z, l = _terminal(model.W, tr.LAM, gamma, hidden)
            assert_allclose(model.Z[-1], z, atol=1.e-10)
            assert_allclose(model.L[-1].dense(), l, atol=1.e-10)

    def test_reorder_and_flip_labels(self):
        x, y = self.training
        order = np.array([3, 4, 1, 5, 2, 0, 6])
        signs = np.array([1., -1., -1., -1., 1., 1., -1.])
        flipped = x[order], y[order]*signs[:, None]
        a = tr.solve(self.p, tr.SCHEDULE)[0]
        b = tr.solve(tr.prepare(flipped), tr.SCHEDULE)[0]
        assert_allclose(b.W, a.W[:, order]*signs, rtol=1.e-7, atol=1.e-9)
        for u, v in zip(a.Z, b.Z):
            assert_allclose(v, u[np.ix_(order, order)]*np.outer(signs, signs), atol=1.e-9)
        assert_allclose(tr.alignment(flipped, b.W, b.Z[-1]),
                        tr.alignment(self.training, a.W, a.Z[-1]), atol=1.e-9)


if __name__ == "__main__":
    unittest.main()
