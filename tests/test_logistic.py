"""Check the fast and fallback binary loss against the two original ufuncs."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit

from experiments.benchmarks.logistic import _reference
from htemtl import model
from htemtl.spectral_step import _values


class LogisticTests(unittest.TestCase):
    def test_limits_and_reductions(self):
        for dtype, bound in [(float, 700.), (float, 701.), (float, 1.e4),
                             (np.float32, 200.)]:
            raw = np.array([-np.inf, -1500., -100., -1., 0., .1, 50., bound], dtype)
            margins = np.tile(raw, (8, 5, 1))
            for axis in (None, 1, (0, 1)):
                for gradient in (False, True):
                    z = margins.copy()
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        value = model._logistic(z, axis, gradient=gradient)
                    assert_allclose(value, np.logaddexp(0., margins).sum(axis=axis),
                                    rtol=5.e-14)
                    if gradient:
                        assert_allclose(z, expit(margins), rtol=5.e-14)

    def test_padded_loss_and_spectral_trials(self):
        rng = np.random.default_rng(150)
        x = [rng.normal(size=(n, 9)) for n in (128, 130, 128, 135, 133)]
        y = [a[:, 0] > 0 for a in x]
        loss = model.PreparedTasks(x, y).loss
        self.assertTrue(any(mask is not None for *_, mask in loss._blocks))
        candidates = [rng.normal(size=loss.shape)*s for s in (0., .5, 1., 2.)]
        with patch.object(model, "_logistic", _reference):
            reference = [loss(w) for w in candidates]
        assert_allclose(_values(loss, candidates), [v for v, _ in reference], rtol=1.e-13)
        for w, (value, grad) in zip(candidates, reference):
            v, g = loss(w)
            assert_allclose(v, value, rtol=1.e-13)
            assert_allclose(g, grad, atol=1.e-14)

    def test_complete_shared_fit(self):
        rng = np.random.default_rng(151)
        x = rng.normal(size=(140, 8))
        y = rng.normal(size=(140, 5)) > 0.
        fold = model.SharedTasks(x, y)
        with patch.object(model, "_logistic", _reference):
            baseline = fold.fit(depth=2, max_iter=9)
        actual = fold.fit(depth=2, max_iter=9)
        assert_allclose(actual.W, baseline.W, atol=1.e-9)
        assert_allclose(actual.objective, baseline.objective, atol=1.e-10)
