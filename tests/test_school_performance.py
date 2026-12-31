"""Boundary modes and pooled validation with uneven cohorts."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.school.school_update import _errors
from htemtl.model import _envelope, _profile


class SchoolPerformanceTests(unittest.TestCase):
    def test_modes_at_and_around_threshold(self):
        # Squared singular values above one are active. Include a boundary
        # mode, a tie above the boundary and a one-dimensional predictor.
        for values in ([0.], [1.], [1.5], [0., 1., 2.], [1., 2., 2.]):
            x = np.pad(np.diag(values), ((0, 2), (0, 0)))
            for w in (x, x.T):
                saved = w.copy()
                value, grad = _envelope(w, .25, .25)
                ref, g = _profile(w, .25, .25)[:2]
                assert_allclose(value, ref, atol=1.e-14)
                assert_allclose(grad, g, atol=1.e-14)
                self.assertFalse(np.shares_memory(grad, w))
                assert_array_equal(w, saved)

    def test_sparse_unordered_groups_and_noncontiguous_rows(self):
        rng = np.random.default_rng(1800)
        tasks = np.array([4, 1, 4, 0, 4, 4, 1, 4, 4, 1, 4])
        cohort = np.array([1, 2, 1, 0, 0, 2, 2, 0, 1, 2, 2])
        x = rng.normal(size=(len(tasks), 10))[:, ::2]
        x[:, :3] = np.eye(3)[cohort]
        y = rng.normal(size=len(x))
        slopes = rng.normal(size=(4, 5, 5))
        offsets = rng.normal(size=(4, 5))
        effects = rng.normal(size=(7, 4, 5, 3))
        shift = rng.normal(size=5)
        params = slopes, offsets, effects, shift
        for data in (x, y, tasks, *params):
            data.flags.writeable = False
        actual = _errors(params, x, y, tasks)
        expected = np.empty((4, 2, 7))
        for i, switch, penalty in np.ndindex(expected.shape):
            errors = [a @ slopes[i, :, t] + offsets[i, t] + effects[penalty, i, t, c]
                      + switch*shift[t] - b for a, b, t, c in zip(x, y, tasks, cohort)]
            expected[i, switch, penalty] = np.sqrt(np.mean(np.square(errors)))
        assert_allclose(actual, expected, atol=1.e-13, rtol=0.)

    def test_large_common_offset_can_cancel(self):
        # A sum-of-squares expansion would lose the within-group variation.
        x = np.tile([1., 0., 0.], (3, 1))
        y = np.array([-1., 0., 1.])
        params = (np.zeros((1, 3, 1)), np.array([[1.e10]]),
                  np.zeros((1, 1, 1, 3)), np.array([-1.e10]))
        scores = _errors(params, x, y, np.zeros(3, dtype=int))
        assert_allclose(scores[0, 1, 0], np.sqrt(2./3.), atol=1.e-12)

    def test_bounded_padding_and_uneven_fallback_agree(self):
        # The same pupils refer to two schools. Appending empty schools
        # forces the unpadded path without changing any observed row.
        x = np.tile(np.eye(3), (8, 1))
        y = np.arange(len(x), dtype=float)
        tasks = np.arange(len(x)) % 2
        rng = np.random.default_rng(1801)
        slopes = rng.normal(size=(5, 3, 12))
        offsets = rng.normal(size=(5, 12))
        effects = rng.normal(size=(9, 5, 12, 3))
        shift = rng.normal(size=12)
        narrow = slopes[:, :, :2], offsets[:, :2], effects[:, :, :2], shift[:2]
        wide = slopes, offsets, effects, shift
        assert_allclose(_errors(narrow, x, y, tasks), _errors(wide, x, y, tasks),
                        rtol=0., atol=1.e-13)
