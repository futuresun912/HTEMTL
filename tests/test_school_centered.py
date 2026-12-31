"""Check local offsets, shared coordinates, cross-validation and hidden controls."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.school.school_centered import ABLATION, WithinSchool, candidates, choose, no_hidden, scores
from experiments.school.school_projection import compare
from experiments.school.school_sizes import summarize


class CenteredTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7535)
        features = [self.rng.normal(size=(n, 3)) for n in (23, 27, 41, 31, 26)]
        self.x = [np.column_stack((a, a[:, 0]-a[:, 1], np.full(len(a), t)))
                  for t, a in enumerate(features)]
        self.y = [a[:, 0] - .5*a[:, 1] + t + self.rng.normal(size=len(a))
                  for t, a in enumerate(self.x)]

    def test_recovery_and_intercept(self):
        compact = WithinSchool(self.x, self.y)
        full = WithinSchool(self.x, self.y, compress=False)
        self.assertEqual(compact.tasks.loss.shape, (3, 5))
        self.assertEqual(full.tasks.loss.shape, (5, 5))
        for a, b in ((compact.tasks.stl(), full.tasks.stl()),
                     (compact.pooled(.01), full.pooled(.01))):
            c, m = compact.raw_parameters(a)
            d, n = full.raw_parameters(b)
            assert_allclose(c, d, atol=1.e-11)
            assert_allclose(m, n, atol=1.e-11)
            for x, y, w, offset in zip(self.x, self.y, c.T, m):
                self.assertAlmostEqual(np.mean(x @ w + offset), np.mean(y), places=12)

    def test_hidden_control(self):
        data = WithinSchool(self.x, self.y)
        h = data.tasks.fit(1., .01, .1, compact=True, max_iter=10)
        ctrl = no_hidden(h)
        self.assertGreater(h.Z[0].left.shape[1], 0)
        assert_allclose(h.W @ h.Z[0] + h.L[0] @ h.W,
                        h.W @ ctrl.Z[0] + ctrl.L[0] @ h.W, atol=1.e-10)
        self.assertEqual(ctrl.L[0].left.shape[1], 0)
        got = data.tasks.fit(1., .01, .1, compact=True, hidden=False, max_iter=10)
        assert_allclose(got.Z[0].dense(), ctrl.Z[0].dense(), atol=1.e-10)

    def test_refit_and_unseen_offsets(self):
        data = WithinSchool(self.x, self.y)
        options = {(k, hp): w for k, hp, w in candidates(data)}
        self.assertEqual(len(options), 15)
        chosen = {"HTEMTL": {(1., 1., .01)}, "pHTEMTL": {(1., 1., .1)},
                  ABLATION: {(1., 1., .1), (1.5, 2., .05)}}
        subset = list(candidates(data, selected=chosen))
        self.assertEqual(len(subset), 4)
        for k, hp, w in subset:
            assert_allclose(w, options[k, hp], atol=1.e-11)
        w = data.tasks.stl()
        self.assertGreater(scores(data, (self.x, [b + 500. for b in self.y]), w)[0], 499)
        assert_allclose(w, data.tasks.stl(), atol=1.e-12)

    def test_invariance_of_validation_and_projection(self):
        best, means = choose((self.x, self.y), controls=False)
        self.assertEqual(set(best), {"STL", "HTEMTL", "pHTEMTL"})
        for model, hp in best.items():
            self.assertEqual(means[model][hp], min(means[model].values()))
        audit = list(compare((self.x, self.y), (self.x, self.y), 1))
        self.assertEqual(len(audit), 9)
        for row in audit:
            if row["model"] != "pHTEMTL":
                self.assertLess(row["max_abs_score_change"], 1.e-7)

    def test_task_weighting(self):
        sizes = np.array([50, 51, 100, 101])
        residuals = [np.array([a]*b, float) for a, b in [(1, 1), (-2, 3), (3, 2), (-4, 2)]]
        rows = list(summarize(sizes, residuals))
        self.assertEqual([r["schools"] for r in rows], [4, 1, 2, 1])
        self.assertEqual([r["pupils"] for r in rows], [8, 1, 5, 2])
        self.assertAlmostEqual(rows[0]["school_mean_rmse"], 2.5)
        self.assertAlmostEqual(rows[0]["rmse"], np.sqrt(63/8))
        self.assertAlmostEqual(rows[0]["mae"], 21/8)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            WithinSchool([np.ones((5, 2))], [np.arange(5)])
        with self.assertRaises(ValueError):
            WithinSchool(self.x, self.y, floor=0)
        fold = WithinSchool(self.x, self.y)
        with self.assertRaises(ValueError):
            fold.raw_parameters(np.ones((1, 1)))
        with self.assertRaises(ValueError):
            fold.pooled(-1.)
