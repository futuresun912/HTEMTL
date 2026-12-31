"""Preserve the public solver contracts while sharing fold statistics."""
import unittest
from unittest.mock import patch
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import rankdata
import htemtl.model as ht
from experiments.school.school import candidates, GRID


class PreparedTests(unittest.TestCase):
    def test_snapshot_and_reuse(self):
        rng = np.random.default_rng(31)
        for reg in (False, True):
            xs = [rng.normal(size=(n, 6)) for n in (12, 14, 12)]
            ys = [np.sign(x[:, 0]) for x in xs]
            p = ht.PreparedTasks(xs, ys, reg)
            w = ht.stl(xs, ys, regression=reg)
            ref = ht.fit(xs, ys, depth=2, regression=reg, max_iter=7)
            xs[1][:] = 0
            ys[0][:] = 1
            assert_allclose(p.stl(), w, atol=1e-12)
            assert_allclose(p.fit(depth=2, max_iter=7).W, ref.W, atol=1e-12)
            with self.assertRaises(ValueError):
                p.stl(max_iter=0)

    def test_separate_selections(self):
        rng = np.random.default_rng(6)
        xs = [rng.normal(size=(20, 4)) for _ in range(5)]
        train = xs, [x[:, 1] for x in xs]
        chosen = {"STL": (0., 0., .01), "HTEMTL": GRID[1], "pHTEMTL": GRID[0]}
        models = {(m, h): w for m, h, w in candidates(train)}
        selected = list(candidates(train, chosen))
        self.assertEqual(len(selected), 3)
        for m, hp, w in selected:
            self.assertEqual(chosen[m], hp)
            assert_allclose(w, models[m, hp], atol=1e-12)

    def test_batched_midranks(self):
        rng = np.random.default_rng(10)
        sizes = [4, 20, 4, 20, 15]
        xs = [rng.integers(-2, 3, size=(n, 1)) for n in sizes]
        ys = [np.arange(n)%2 for n in sizes]
        ranks = [rankdata(x[:, 0])[y > 0].sum() for x, y in zip(xs, ys)]
        expected = [(r - p*(p+1)/2) / p / (n-p)
                    for r, p, n in zip(ranks, map(sum, ys), sizes)]
        _, auc = ht.metrics(xs, ys, np.ones((1, len(xs))))
        self.assertAlmostEqual(auc, np.mean(expected))

    def test_school_hidden_map_control(self):
        rng = np.random.default_rng(84)
        xs = [rng.normal(size=(n, 6)) for n in (11, 19, 14, 16)]
        train = xs, [x[:, 0] + x[:, 1] for x in xs]
        base = {(m, hp): w for m, hp, w in candidates(train)}
        with patch.object(ht.PreparedTasks, "fit", autospec=True,
                          side_effect=ht.PreparedTasks.fit) as solver:
            expanded = {(m, hp): w for m, hp, w in candidates(train, ablate=True)}
        self.assertEqual(solver.call_count, 3 * len(GRID))
        self.assertEqual(expanded.keys() - base.keys(),
                         {("pHTEMTL_no_L", hp) for hp in GRID})
        for key in base:
            assert_allclose(expanded[key], base[key], atol=1e-12)
        chosen = {"STL": (0., 0., .1), "HTEMTL": GRID[1],
                  "pHTEMTL": GRID[2], "pHTEMTL_no_L": GRID[0]}
        selected = list(candidates(train, chosen, ablate=True))
        self.assertCountEqual([(m, hp) for m, hp, _ in selected], chosen.items())
        for m, hp, w in selected:
            assert_allclose(w, expanded[m, hp], atol=1e-12)
        problem = ht.PreparedTasks(*train, regression=True)
        shallow = problem.fit(*GRID[0], hidden=False, max_iter=40, init=problem.stl(.1))
        ref = problem.fit(*GRID[0], hidden=False, depth=2, max_iter=40, init=shallow)
        assert_allclose(expanded["pHTEMTL_no_L", GRID[0]], ref.W, atol=1e-12)
