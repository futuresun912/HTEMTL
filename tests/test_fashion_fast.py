"""Mixed descriptor, numerical agreement and study accounting checks."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.images.fashion_fast import fit_fast, multiscale_fast, predict_fast
from experiments.images.fashion_fast_study import order
from experiments.images.fashion_kernel import multiscale
from experiments.images.fashion_predict import fit_fashion


class FastDescriptorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7102)
        self.x = rng.integers(0, 256, (41, 784), dtype=np.uint8)

    def test_sparse_edges_and_constants(self):
        a = np.zeros((35, 784), np.float32)
        a[0] = 255
        a[1] = 1
        a[2] = np.arange(784) % 256
        a[3] = (np.arange(784) % 2) * 255
        a[4:32, :28] = np.eye(28)*255
        a[32, -1] = 1.
        a[33] = self.x[0]
        before = a.copy()
        fast = multiscale_fast(a)
        assert_array_equal(a, before)
        assert_array_equal(fast[[0, 1, 34]], 0.)
        assert_allclose(fast, multiscale(a), atol=2.e-6, rtol=0.)
        assert_allclose(np.linalg.norm(fast[2:34], axis=1), 1., atol=3.e-7)
        self.assertEqual(fast.dtype, np.float32)

    def test_reflection_and_batch_isolation(self):
        x = self.x
        f = multiscale_fast(x)
        flipped = x.reshape(-1, 28, 28)[:, :, ::-1].reshape(-1, 784)
        assert_allclose(f, multiscale_fast(flipped), atol=1.e-5)
        assert_allclose(f, multiscale(x), atol=2.e-6)
        assert_allclose(f, multiscale_fast(np.asfortranarray(x)), atol=2.e-6)
        x[16] = 0
        assert_allclose(f[:16], multiscale_fast(x[:16]), atol=2.e-6)
        assert_allclose(f[17:], multiscale_fast(x)[17:], atol=2.e-6)

    def test_input_guards(self):
        for x in (self.x[0], self.x[:0], self.x[:, 1:], self.x*1.j,
                  np.full_like(self.x, -1, dtype=float),
                  np.full_like(self.x, 256, dtype=float),
                  np.full_like(self.x, np.nan, dtype=float)):
            with self.assertRaises(ValueError):
                multiscale_fast(x)
        with self.assertRaises(ValueError):
            fit_fast(self.x, np.ones(41))
        with self.assertRaises(ValueError):
            fit_fast(self.x[:40].reshape(5, 8, 784), np.ones((5, 7)), rank=10)

    def test_compatible_predictors(self):
        x, q = self.x[:24].reshape(3, 8, -1), self.x[24:]
        y = np.tile([0., 1.]*4, (3, 1))
        for depth in (1, 2):
            ref = fit_fashion(x, y, depth=depth, rank=10)
            fast = fit_fast(x, y, depth=depth, rank=10)
            expected = ref.predict(q)
            for fit in (ref, fast):
                assert_allclose(predict_fast(fit, q, batch_size=5), expected, atol=3.e-5)
                assert_allclose(fit.predict(q), expected, atol=3.e-5)
        with self.assertRaises(ValueError):
            predict_fast(ref, q, batch_size=0)


class FastStudyTests(unittest.TestCase):
    def test_paired_archive(self):
        self.assertEqual(list(order(410)), list(order(411))[::-1])
        with (RESULTS / 'fashion_fast.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        records = {(int(r['seed']), r['encoder'], r['model']): r for r in rows}
        self.assertEqual(len(records), 80)
        self.assertEqual(len(rows), len(records))
        for seed in range(410, 420):
            for name in ('original', 'fast'):
                split = [records[seed, name, model] for model in
                         ('STL', 'HTEMTL', 'pHTEMTL', 'pHTEMTL-L0')]
                self.assertEqual(len({r['pipeline_cpu_s'] for r in split}), 1)
                a = split[0]
                self.assertAlmostEqual(float(a['pipeline_cpu_s']),
                    sum(float(a[k+'_cpu_s']) for k in ('encode', 'project', 'fit')))
                for r in split:
                    self.assertTrue(0 <= float(r['er']) <= 1)
                    self.assertTrue(0 <= float(r['auc']) <= 1)
                    self.assertLess(float(r['held_max_abs_delta']), 2.e-6)
                    self.assertLess(float(r['train_max_abs_delta']), 2.e-6)
                    previous = records[seed, 'original', r['model']]
                    for field in ('lam', 'gamma', 'beta', 'val_er', 'val_auc', 'er', 'auc'):
                        self.assertEqual(r[field], previous[field])
                    self.assertEqual(int(r['changed_decisions']), 0)
                    self.assertEqual(float(r['score_max_abs_delta']), 0.)
