"""Batch sizes may fit in int8 even when the query row count does not."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.images.cifar_predict import CifarPredictor
from experiments.images.fashion_predict import fit_fashion


class ImageBatchTests(unittest.TestCase):
    def test_cifar_final_partial_batch(self):
        rng = np.random.default_rng(19051)
        weights = rng.normal(size=(64*12 + 320, 2))
        model = CifarPredictor(weights, np.zeros(2), 12)
        images = rng.integers(256, size=(130, 3072), dtype=np.uint8)
        with np.errstate(over="raise"):
            assert_allclose(model.predict(images, batch_size=np.int8(24)),
                            model.predict(images, batch_size=24))

    def test_fashion_final_partial_batch(self):
        rng = np.random.default_rng(19052)
        train = rng.integers(256, size=(2, 6, 784), dtype=np.uint8)
        model = fit_fashion(train, np.tile([0, 1], (2, 3)), rank=4)
        query = rng.integers(256, size=(130, 784), dtype=np.uint8)
        with np.errstate(over="raise"):
            assert_allclose(model.predict(query, batch_size=np.int8(24)),
                            model.predict(query, batch_size=24))
