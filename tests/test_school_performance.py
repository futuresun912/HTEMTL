"""Boundary modes and pooled validation with uneven cohorts."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.school.school_update import _errors
from htemtl.model import _envelope, _profile


class SchoolPerformanceTests(unittest.TestCase):
    def test_modes_at_and_around_threshold(self):
        # Squared singular values above one are active. Include a boundary
        # mode, a tie above the boundary and a one-dimensional predictor.
        for values in ([0.], [1.], [1.5], [0., 1., 2.], [1., 2., 2.]):
            x = np.pad(np.diag(values), ((0, 2), (0, 0)))
            for w in (x, x.T):
                saved = w.copy()
                value, grad = _envelope(w, .25, .25)
                ref, g = _profile(w, .25, .25)[:2]
                assert_allclose(value, ref, atol=1.e-14)
                assert_allclose(grad, g, atol=1.e-14)
                self.assertFalse(np.shares_memory(grad, w))
                assert_array_equal(w, saved)

    def test_sparse_unordered_groups_and_noncontiguous_rows(self):
        rng = np.random.default_rng(1800)
        tasks = np.array([4, 1, 4, 0, 4, 4, 1, 4, 4, 1, 4])
        cohort = np.array([1, 2, 1, 0, 0, 2, 2, 0, 1, 2, 2])
        x = rng.normal(size=(len(tasks), 10))[:, ::2]
        x[:, :3] = np.eye(3)[cohort]
        y = rng.normal(size=len(x))
        slopes = rng.normal(size=(4, 5, 5))
        offsets = rng.normal(size=(4, 5))
        effects = rng.normal(size=(7, 4, 5, 3))
        shift = rng.normal(size=5)
        params = slopes, offsets, effects, shift
        for data in (x, y, tasks, *params):
            data.flags.writeable = False
        actual = _errors(params, x, y, tasks)
        expected = np.empty((4, 2, 7))
        for i, switch, penalty in np.ndindex(expected.shape):
            errors = [a @ slopes[i, :, t] + offsets[i, t] + effects[penalty, i, t, c]
                      + switch*shift[t] - b for a, b, t, c in zip(x, y, tasks, cohort)]
            expected[i, switch, penalty] = np.sqrt(np.mean(np.square(errors)))
        assert_allclose(actual, expected, atol=1.e-13, rtol=0.)

    def test_large_common_offset_can_cancel(self):
        # A sum-of-squares expansion would lose the within-group variation.
        x = np.tile([1., 0., 0.], (3, 1))
        y = np.array([-1., 0., 1.])
        params = (np.zeros((1, 3, 1)), np.array([[1.e10]]),
                  np.zeros((1, 1, 1, 3)), np.array([-1.e10]))
        scores = _errors(params, x, y, np.zeros(3, dtype=int))
        assert_allclose(scores[0, 1, 0], np.sqrt(2./3.), atol=1.e-12)

    def test_bounded_padding_and_uneven_fallback_agree(self):
        # The same pupils refer to two schools. Appending empty schools
        # forces the unpadded path without changing any observed row.
        x = np.tile(np.eye(3), (8, 1))
        y = np.arange(len(x), dtype=float)
        tasks = np.arange(len(x)) % 2
        rng = np.random.default_rng(1801)
        slopes = rng.normal(size=(5, 3, 12))
        offsets = rng.normal(size=(5, 12))
        effects = rng.normal(size=(9, 5, 12, 3))
        shift = rng.normal(size=12)
        narrow = slopes[:, :, :2], offsets[:, :2], effects[:, :, :2], shift[:2]
        wide = slopes, offsets, effects, shift
        assert_allclose(_errors(narrow, x, y, tasks), _errors(wide, x, y, tasks),
                        rtol=0., atol=1.e-13)


class DeploymentTests(unittest.TestCase):
    @staticmethod
    def training():
        rng = np.random.default_rng(19100)
        x = [np.column_stack((np.eye(3)[np.arange(n) % 3], rng.normal(size=(n, 3))))
             for n in (15, 18, 23, 25)]
        y = [i + 1.2*a[:, 3] + rng.normal(size=len(a)) for i, a in enumerate(x)]
        return x, y

    def test_single_model_matches_complete_selection_and_refit(self):
        from experiments.school import school_update as study

        data = self.training()
        best, table = study.select(data, power=.5)
        selected = study.refit(data, best, power=.5)
        query = [v[:i] for i, v in enumerate(data[0])]
        for name in ("HTEMTL", study.DEEP, study.ABLATION):
            model = study.fit_school(*data, method=name, power=.5)
            self.assertEqual(model.settings, best[name])
            self.assertAlmostEqual(model.cv_rmse, table[name][best[name]], places=12)
            slopes, offsets = selected[name]
            assert_allclose(model.slopes, slopes, atol=1.e-12)
            assert_allclose(model.intercepts, offsets, atol=1.e-12)
            for z, a, b, pred in zip(query, slopes.T, offsets, model.predict(query), strict=True):
                assert_allclose(pred, z @ a + b, atol=1.e-12)

    def test_skipped_fits_and_grids(self):
        from unittest.mock import patch
        from experiments.school import school_update as study
        from htemtl.model import PreparedTasks

        data = self.training()
        _, reference = study.select(data)
        for name, calls in (("HTEMTL", 30), (study.DEEP, 60), (study.ABLATION, 60)):
            with patch.object(PreparedTasks, "fit", autospec=True,
                              side_effect=PreparedTasks.fit) as solver:
                best, scores = study.select(data, method=name)
            self.assertEqual(solver.call_count, calls)
            self.assertEqual(list(best), [name])
            self.assertEqual(list(scores[name]), list(reference[name]))
            assert_allclose(list(scores[name].values()), list(reference[name].values()),
                            atol=1.e-12, rtol=0.)

    def test_invalid_method_and_queries(self):
        from experiments.school import school_update as study

        x, y = self.training()
        for name in (None, "unknown", study.MATCHED):
            with self.assertRaises(ValueError):
                study.fit_school(x, y, method=name)
        fit = study.fit_school(x, y, method="HTEMTL")
        first = x[0]
        invalid = [first[:, :-1], first.astype(complex), np.zeros_like(first),
                   np.full_like(first, np.inf)]
        for query in (x[:-1], *([a] + x[1:] for a in invalid)):
            with self.assertRaises(ValueError):
                fit.predict(query)

    def test_sparse_and_fallback_eigensolves(self):
        from unittest.mock import patch
        import htemtl.model as ht

        rng = np.random.default_rng(19101)
        q = np.linalg.qr(rng.normal(size=(100, 18)))[0]
        # Include a zero matrix, a dominant mode below threshold, tied
        # active modes, a threshold mode, and a very small penalty.
        with patch.object(ht, "dsyevr", wraps=ht.dsyevr) as partial:
            for s, gamma in (([0.], 1.), ([.9, .8], 1.), ([6., .5], 1.),
                             ([6., 2., 2., 1.], 1.), ([6., .5], 1.e-9)):
                value = q * np.pad(s, (0, 18-len(s)))
                for w in (value, value.T):
                    actual, gradient = ht._envelope(w, 1., gamma)
                    ref, direct = ht._profile(w, 1., gamma)[:2]
                    assert_allclose(actual, ref, atol=1.e-12, rtol=1.e-12)
                    assert_allclose(gradient, direct, atol=1.e-12, rtol=1.e-12)
            self.assertEqual(partial.call_count, 6)
        with patch.object(ht, "dsyevr", return_value=(None, None, None, None, 1)):
            w = q * np.r_[6., np.ones(17)*.5]
            actual, gradient = ht._envelope(w, 1., 1.)
            ref, direct = ht._profile(w, 1., 1.)[:2]
            assert_allclose(actual, ref, atol=1.e-12)
            assert_allclose(gradient, direct, atol=1.e-12)

    def test_fit_archive_pairs(self):
        import csv
        from experiments import RESULTS
        from experiments.benchmarks.school_fit import SEEDS, MODES

        with (RESULTS / "school_fit.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([(int(r["repeat"]), int(r["seed"]), r["requested"]) for r in rows],
                         [(i, s, m) for i in (1, 2) for s in SEEDS for m in MODES])
        for r in rows:
            self.assertEqual(int(r["matching_settings"]), 5 if r["requested"] == "all" else 1)
            for key in ("max_cv_gap", "max_rmse_gap", "max_mae_gap"):
                self.assertTrue(0 <= float(r[key]) <= 1.e-8)

    def test_held_out_configurations(self):
        import csv
        from experiments import RESULTS
        from experiments.benchmarks.school_fit import SEEDS
        from experiments.school.school_update import ABLATION, DEEP, MATCHED

        with (RESULTS / "school_scores.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        methods = ("STL", "pooled", "HTEMTL", DEEP, ABLATION, MATCHED)
        index = {(int(r["seed"]), r["model"]): r for r in rows}
        self.assertEqual(len(index), len(rows))
        self.assertEqual(set(index), {(s, m) for s in SEEDS for m in methods})
        for seed in SEEDS:
            for key in ("lam", "gamma", "beta", "shift", "alpha"):
                self.assertEqual(index[seed, DEEP][key], index[seed, MATCHED][key])
        for r in rows:
            self.assertTrue(all(0 <= float(r[k]) < np.inf for k in ("cv_rmse", "rmse", "mae")))
