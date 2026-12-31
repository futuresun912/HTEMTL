"""Check training isolation, shrinkage, descriptor fusion and projection reuse."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.images.fashion_edges import raw_edges
from experiments.images.fashion_features import encode
from experiments.images.fashion_kernel import centered, fuse, multiscale, prepare, shrink_tasks
from experiments.images.fashion_normalize import norm, project_center
from experiments.images.image_experiment import tasks


class KernelTests(unittest.TestCase):
    def test_multiscale(self):
        rng = np.random.default_rng(676)
        images = rng.integers(0, 256, size=(129, 784), dtype=np.uint8)
        images[0] = 0
        x = multiscale(images)
        y = encode(images) + raw_edges(images)
        assert_allclose(x, y / norm(y), atol=1e-6)
        assert_array_equal(x[0], 0.)
        assert_allclose(norm(x[1:]), 1., atol=1e-6)
        flipped = images[:3].reshape(-1, 28, 28)[:, :, ::-1].reshape(-1, 784)
        assert_allclose(multiscale(flipped), x[:3], atol=1e-5)

    def test_shrinkage_and_task_mean(self):
        rng = np.random.default_rng(689)
        a, b = rng.normal(size=(5, 8, 4)), rng.normal(size=(5, 12, 4))
        for (x, y), (u, v) in zip(shrink_tasks(a, b, fraction=1), tasks([a, b])):
            assert_allclose(x, u)
            assert_array_equal(y, v)
        mu = .3 * a.mean(axis=1, keepdims=True)
        s = np.sqrt(((a - mu)**2).mean(axis=(1, 2), keepdims=True))
        tr, va = shrink_tasks(a, b, fraction=.3)
        assert_allclose(tr[0][:, :, :-1], (a - mu) / s)
        assert_allclose(va[0][:, :, :-1], (b - mu) / s)
        assert_array_equal(va[0][:, :, -1], 1.)

    def test_isolation(self):
        rng = np.random.default_rng(625)
        x, held = rng.normal(size=(46, 21)), rng.normal(size=(12, 21))
        x, held = x/norm(x), held/norm(held)
        a, b = centered(x, held, rank=10)
        held[-1] *= 100.
        u, v = centered(x, held, rank=10)
        assert_allclose(a, u)
        assert_allclose(b[:-1], v[:-1])

    def test_previous_equivalence(self):
        rng = np.random.default_rng(890)
        x, held = rng.normal(size=(180, 63)), rng.normal(size=(40, 63))
        x, held = x/norm(x), held/norm(held)
        va, te = (rng.integers(i, i+10, size=(9, 6)) for i in (0, 10))
        a, b = project_center(x, held)
        previous = tasks([a.reshape(9, 20, -1), b[va], b[te]])
        for (p, q), (u, v) in zip(previous, prepare(x, held, (9, 20), va, te, 7., 1.)):
            assert_allclose(p, u, atol=1e-10)
            assert_array_equal(q, v)

    def test_invalid(self):
        x = np.ones((2, 4, 3))
        for q in (-.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                shrink_tasks(x, fraction=q)
        with self.assertRaises(ValueError):
            shrink_tasks(x, np.ones((2, 3, 3)), fraction=.5)
        with self.assertRaises(ValueError):
            fuse(x[:, 1], x[:, 1, :2])
        with self.assertRaises(ValueError):
            prepare(x[:, 0], x[:, 0], (2, 1), np.array([[0], [2]]),
                    np.array([[1], [1]]), 7., 1.)


class KernelStudyTests(unittest.TestCase):
    def test_archived_selection(self):
        from experiments.images.fashion_kernel import select_variant, SELECTED
        with (RESULTS / "fashion_kernel_dev.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 45)
        self.assertEqual(select_variant(rows), SELECTED)
        self.assertEqual(select_variant(reversed(rows)), SELECTED)
        with self.assertRaises(ValueError):
            select_variant(rows[:-1])
        with self.assertRaises(ValueError):
            select_variant(rows + rows[:1])

    def test_archive_alignment(self):
        from experiments.images.fashion_kernel import SELECTED
        with (RESULTS / "fashion_kernel.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        expected = {(seed, arm, model) for seed in range(300, 310)
                    for arm in ("previous", "selected")
                    for model in ("STL", "HTEMTL", "pHTEMTL", "pHTEMTL-L0")}
        for r in rows:
            expected.remove((int(r["seed"]), r["pipeline"], r["model"]))
            config = (r["features"], float(r["temperature"]), float(r["fraction"]))
            self.assertEqual(config, SELECTED if r["pipeline"] == "selected"
                             else ("smooth", 7., 1.))
            for key in ("val_er", "val_auc", "er", "auc"):
                self.assertTrue(0 <= float(r[key]) <= 1)
            self.assertGreater(float(r["pipeline_cpu_s"]), 0)
            self.assertAlmostEqual(float(r["prep_cpu_s"]) + float(r["fit_cpu_s"]),
                                   float(r["pipeline_cpu_s"]))
        self.assertFalse(expected)
