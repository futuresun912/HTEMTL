"""Regression checks for the unfiltered Fashion-MNIST descriptor."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.images.fashion_edges import raw_edges, selected_tasks
from experiments.images.fashion_features import encode
from experiments.images.fashion_normalize import project_center
from experiments.images.image_experiment import tasks


class RawEdgesTest(unittest.TestCase):
    def test_reference_without_gaussian(self):
        images = np.random.default_rng(583).integers(0, 256, (71, 784), dtype=np.uint8)
        original = images.copy()
        # Use the old, independent implementation with only smoothing disabled.
        with patch('experiments.images.fashion_features.gaussian_filter', side_effect=lambda x, sigma: x):
            expected = encode(images)
        actual = raw_edges(images)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.shape, (71, 1568))
        assert_array_equal(images, original)
        assert_allclose(actual, expected, atol=2.e-6)
        assert_allclose(np.linalg.norm(actual, axis=1), 1., atol=2.e-7)

    def test_reflection_and_isolation(self):
        images = np.random.default_rng(584).integers(0, 256, (66, 784), dtype=np.uint8)
        features = raw_edges(images)
        mirrored = images.reshape(-1, 28, 28)[:, :, ::-1].reshape(-1, 784)
        assert_allclose(raw_edges(mirrored), features, atol=3.e-6)
        assert_allclose(raw_edges(images[63:65]), features[63:65], atol=2.e-7)
        images[-1] = 105
        new = raw_edges(images)
        assert_array_equal(new[:-1], features[:-1])
        assert_array_equal(new[-1], 0.)

    def test_orientation_axes(self):
        horizontal = np.broadcast_to(np.arange(28), (28, 28))
        images = np.stack([horizontal, horizontal.T]).reshape(2, -1)
        base = raw_edges(images).reshape(2, -1, 16)
        # Horizontal reflection exchanges right and left, preserves down.
        assert_array_equal(np.flatnonzero(base[0].sum(axis=0)), [0, 8])
        assert_array_equal(np.flatnonzero(base[1].sum(axis=0)), [4])

    def test_invalid_shape(self):
        for shape in ((0, 784), (10, 786), (2, 28, 28)):
            with self.assertRaises(ValueError):
                raw_edges(np.zeros(shape))

    def test_selected_projection_preserves_reused_ids_and_task_order(self):
        rng = np.random.default_rng(585)
        features = rng.normal(size=(200, 64))
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        sampled, held = features[:180], features[180:]
        va = rng.integers(0, 7, size=(9, 4))
        te = rng.integers(10, 16, size=(9, 4))
        a, b = project_center(sampled, held)
        expected = tasks([a.reshape(9, 20, -1), b[va], b[te]])
        actual = selected_tasks(sampled, held, (9, 20), va, te)
        for (x, y), (u, v) in zip(expected, actual):
            assert_array_equal(y, v)
            assert_allclose(x, u, atol=1.e-10)

    def test_selected_projection_with_original_centered_encoder(self):
        rng = np.random.default_rng(586)
        pixels = rng.integers(0, 256, size=(218, 784), dtype=np.uint8)
        sampled, held = encode(pixels[:180]), encode(pixels[180:])
        va = rng.integers(0, 11, size=(9, 8))
        te = rng.integers(21, 30, size=(9, 8))
        a, b = project_center(sampled, held)
        expected = tasks([a.reshape(9, 20, -1), b[va], b[te]])
        actual = selected_tasks(sampled, held, (9, 20), va, te)
        for (x, y), (u, v) in zip(expected, actual):
            assert_array_equal(y, v)
            assert_allclose(x, u, atol=2.e-5)


if __name__ == '__main__':
    unittest.main()
