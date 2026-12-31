"""Guard against using held-out rows in gradient normalization or KPCA."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.images.fashion_normalize import norm, project_center


class CenterTests(unittest.TestCase):
    def test_radius_and_mean(self):
        rng = np.random.default_rng(40)
        train = rng.normal(size=(80, 7))
        mean = train.mean(axis=0)
        other = np.stack([mean, 3 * mean, -mean])
        with patch("experiments.images.fashion_normalize.embedding", side_effect=lambda a, b: (a, b)):
            a, b = project_center(train, other, power=1.)
            r = np.sqrt(np.mean(norm(train-mean)**2))
            assert_allclose(norm(a), r)
            assert_allclose(norm(b[1:]), r)
            assert_array_equal(b[0], np.zeros(7))
            c, d = project_center(train, other, power=0.)
            assert_allclose(c, train-mean)
            assert_allclose(d, other-mean)

    def test_isolation(self):
        rng = np.random.default_rng(410)
        raw = rng.normal(size=(232, 80))
        raw /= norm(raw)
        train, test = raw[:220], raw[220:].copy()
        original = train.copy()
        a, b = project_center(train, test)
        test[-1] *= -100.
        c, d = project_center(train, test)
        assert_array_equal(train, original)
        assert_allclose(a, c, atol=1.e-11)
        assert_allclose(b[:-1], d[:-1], atol=1.e-11)
        self.assertGreater(np.linalg.norm(b[-1] - d[-1]), .01)


if __name__ == "__main__":
    unittest.main()
