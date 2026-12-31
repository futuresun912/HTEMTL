import unittest

import numpy as np

from experiments.images.fashion_features import encode, project


class FashionFeaturesTest(unittest.TestCase):
    def test_reflection_and_batch_independence(self):
        rng = np.random.default_rng(19)
        x = rng.integers(0, 256, size=(6, 784), dtype=np.uint8)
        z = x.reshape(-1, 28, 28)[:, :, ::-1].reshape(-1, 784)
        features = encode(x)
        self.assertEqual(features.shape, (6, 1568))
        np.testing.assert_allclose(encode(z), features, atol=3.e-6)
        np.testing.assert_allclose(encode(x[:1]), features[:1], atol=1.e-7)
        np.testing.assert_array_equal(encode(np.zeros_like(x)), 0.)

    def test_training_kernel_and_held_out_isolation(self):
        rng = np.random.default_rng(20)
        x = rng.normal(size=(26, 12)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        a, b = project(x[:20], x, 10)
        c, d = project(x[:20], x[20:22], 10)
        np.testing.assert_allclose(b[:20], a, atol=3.e-6)
        np.testing.assert_allclose(a, c, atol=3.e-6)
        np.testing.assert_allclose(b[20:22], d, atol=3.e-6)
        np.testing.assert_allclose(a.mean(0), 0., atol=1.e-6)


if __name__ == '__main__':
    unittest.main()
