import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.images.cifar_predict import fit_cifar
from experiments.images.cifar_signed import SELECTED, choose, fit_all, prepare, score, signed
from htemtl.model import PreparedTasks, metrics
from experiments.images.image_experiment import pca, tasks


class CifarTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1718)
        self.x = self.rng.integers(0, 256, (43, 3072), dtype=np.uint8)
        self.ids = np.arange(30).reshape(3, 10)
        self.y = np.tile(np.repeat([1., -1.], 5), (3, 1))

    def test_batches_and_zero(self):
        for bins in (12, 16):
            x = np.concatenate([self.x, self.x[:25]])
            f = signed(x, bins)
            self.assertEqual(f.shape, (68, 64*bins+320))
            assert_allclose(f[-4:], signed(x[-4:], bins), atol=1.e-6)
            assert_allclose(signed(0*x[:2], bins), 0.)
        with self.assertRaises(ValueError):
            signed(self.x, 7)

    def test_gather_and_normalization(self):
        a = self.rng.normal(size=(30, 13))
        b = self.rng.normal(size=(50, 13))
        ids = self.rng.integers(0, 50, size=(3, 20))
        train, test = tasks([a[self.ids], b[ids]])
        fold, center, sd = prepare(a, self.ids, 1.)
        expected = PreparedTasks(*train)
        w = self.rng.normal(size=(14, 3))
        assert_allclose(fold.loss(w)[1], expected.loss(w)[1], atol=1.e-12)
        assert_allclose(score(b, ids, center, sd, w), metrics(*test, w))
        with self.assertRaises(ValueError):
            prepare(a, self.ids[:, :7], 1.)

    def test_folded_score(self):
        bins, power, fraction = SELECTED
        a, b, e = pca(signed(self.x[:30], bins), signed(self.x[30:], bins), 8)
        divisor = (e/e.mean())**power
        fold, center, sd = prepare(a/divisor, self.ids, fraction)
        for depth, (_, w) in enumerate(fit_all(fold, controls=False), 1):
            expected = ((b/divisor) @ w[:-1] - (w[:-1].T*center).sum(1))/sd + w[-1]
            actual = fit_cifar(self.x, self.ids, self.y, depth=depth, rank=8)
            assert_allclose(actual.predict(self.x[30:], batch_size=3), expected, atol=4.e-5)
            with self.assertRaises(ValueError):
                actual.predict(self.x[30:], batch_size=0)

    def test_training_ids_only(self):
        ids = self.ids.copy()
        ids[0] = ids[2, ::-1]
        model = fit_cifar(self.x, ids, self.y, rank=6)
        self.x[:10] = 0
        again = fit_cifar(self.x, ids, self.y, rank=6)
        assert_allclose(model.weights, again.weights)
        with self.assertRaises(ValueError):
            fit_cifar(self.x, ids, self.y, rank=20)

    def test_archive(self):
        with (RESULTS / "cifar_signed_dev.csv").open() as f:
            dev = list(csv.DictReader(f))
        self.assertEqual(choose(dev), SELECTED)
        with self.assertRaises(ValueError):
            choose(dev[:-1])
        with (RESULTS / "cifar_signed.csv").open() as f:
            records = list(csv.DictReader(f))
        self.assertEqual(len(records), 80)
        self.assertEqual({(int(r['seed']), r['pipeline'], r['model']) for r in records},
                         {(s, m, t) for s in range(430, 440) for m in ('signed', 'unsigned')
                          for t in ('HTEMTL', 'pHTEMTL', 'pHTEMTL-L0', 'STL')})
