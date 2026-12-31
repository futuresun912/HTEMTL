import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.school.school_centered import WithinSchool
from experiments.school.school_offsets import offset_adjustment


class OffsetTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(644)
        self.x = [rng.normal(size=(n, 4)) for n in (7, 11, 20, 23)]
        self.y = [x[:, 0] + j + rng.normal(size=len(x)) for j, x in enumerate(self.x)]

    def shift(self, x, y):
        return offset_adjustment((x, y), WithinSchool(x, y))

    def test_permutation_and_units(self):
        base = self.shift(self.x, self.y)
        assert_allclose(self.shift(self.x[::-1], self.y[::-1]), base[::-1], atol=1.e-12)
        assert_allclose(self.shift([a+2 for a in self.x], [b*3-4 for b in self.y]),
                        base*3, atol=1.e-12)
        self.assertLess(base[-1], 0.)
        self.assertGreater(base[0], 0.)

    def test_no_sampling_noise(self):
        x = [np.zeros_like(a) for a in self.x]
        y = [np.full(len(a), j) for j, a in enumerate(x)]
        fit = WithinSchool(x, y, compress=False)
        assert_allclose(offset_adjustment((x, y), fit), 0.)

    def test_small_samples_shrink_more(self):
        x = [np.zeros((n, 2)) for n in (4, 40, 4, 40)]
        y = [np.tile([j-.5, j+.5], len(a)//2) for a, j in zip(x, (0, 0, 2, 2))]
        fit = WithinSchool(x, y, compress=False)
        shift = offset_adjustment((x, y), fit)
        self.assertTrue(0. < shift[1] < shift[0] < 1.)
        assert_allclose(shift[2:], -shift[:2])

    def test_reject_single_school(self):
        with self.assertRaises(ValueError):
            self.shift(self.x[:1], self.y[:1])
