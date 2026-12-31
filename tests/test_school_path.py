"""Tenfold exclusion, batched consensus equations and replay checks."""
import csv
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.school.school import fold
from experiments.school.school_centered import WithinSchool
from experiments.school.school_cohorts import select_cohorts
from experiments.school.school_consensus import fit_consensus, pooled_shift
from experiments.school.school_consensus_study import GRID
from experiments.school.school_path import _fit, _moments, _path, select_path


class PathTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(96)
        x, y = [], []
        for j in range(16):
            n = 10 + 4*j
            cohorts = np.eye(3)[np.arange(n) % (j % 3+1)]
            z = rng.normal(size=(n, 4))
            x.append(np.c_[cohorts, z, z[:, :1], np.ones(n)])
            y.append(z[:, 0] + .2*z[:, 2] + .4*rng.normal(size=n)
                     + .1*j*cohorts[:, 0] + 2.)
        self.train = x, y

    def test_statistics_against_training_only_rows(self):
        for i, stats in enumerate(_moments(*self.train)):
            (x, y), (xt, yt) = fold(self.train, i)
            assert_array_equal(stats.held, np.column_stack((np.vstack(xt), np.concatenate(yt))))
            for j, (a, b) in enumerate(zip(x, y, strict=True)):
                z = np.column_stack((a, b))
                self.assertEqual(stats.n[j], len(z))
                assert_allclose(stats.mean[j], z.mean(0), atol=1.e-13)
                z -= z.mean(0)
                assert_allclose(stats.scatter[j], z.T@z, atol=1.e-12)

    def test_held_inputs_and_labels_are_excluded(self):
        # Even an outlier too large for a stable total-minus-held deletion
        # cannot contaminate the other nine blocks forming this fit.
        idx = 3
        ref = list(_moments(*self.train))[idx]
        for a, b in zip(*self.train, strict=True):
            held = np.array_split(np.arange(len(b)), 10)[idx]
            a[held, 3:] = 1.e20
            b[held] = -1.e20
        changed = list(_moments(*self.train))[idx]
        assert_array_equal(changed.mean, ref.mean)
        assert_array_equal(changed.scatter, ref.scatter)
        for a, b in zip(_fit(ref), _fit(changed), strict=True):
            assert_array_equal(a, b)

    def test_all_slope_penalties(self):
        data = WithinSchool(*fold(self.train, 0)[0])
        start = data.pooled(.001)[:, 0]
        weights = data.reweighted(.5)
        loss = weights.loss
        raw = _path(loss.gram, loss.xy, loss.const, start)
        slopes, offsets = _fit(next(_moments(*self.train)))
        for i, eta in enumerate(GRID):
            ref = fit_consensus(weights, start, eta=eta)
            assert_allclose(raw[i], ref.W, atol=1.e-8)
            a, b = data.raw_parameters(ref.W)
            assert_allclose(slopes[i], a, atol=1.e-8)
            assert_allclose(offsets[i], b+pooled_shift(data, start), atol=1.e-8)

    def test_all_81_scores(self):
        hp, scores = select_path(self.train)
        best, ref = select_cohorts(self.train)
        self.assertEqual(hp, best)
        assert_allclose(scores, ref, rtol=0., atol=1.e-8)

    def test_constant_target_and_missing_cohorts(self):
        x, y = self.train
        hp, scores = select_path((x, [b*0. for b in y]))
        self.assertEqual(hp, (0., np.inf))
        assert_array_equal(scores, np.zeros((9, 9)))

    def test_invalid_inputs(self):
        x, y = self.train
        x[0][0, :3] = 0.
        with self.assertRaises(ValueError):
            select_path(self.train)
        with self.assertRaises(ValueError):
            select_path(([a[1:10] for a in x], [b[1:10] for b in y]))

    def test_archive(self):
        with (RESULTS / "school_path.csv").open() as f:
            timings = list(csv.DictReader(f))
        with (RESULTS / "school_path_groups.csv").open() as f:
            errors = list(csv.DictReader(f))
        self.assertEqual([int(t['seed']) for t in timings], list(range(650, 670)))
        self.assertEqual(len(errors), 160)
        for t in timings:
            self.assertLessEqual(float(t['cv_max_delta']), 1.e-8)
            self.assertEqual(float(t['test_max_delta']), 0.)
            self.assertAlmostEqual(float(t['reference_total_s'])/float(t['path_total_s']),
                                   float(t['speedup']))
            for key in ('cohorts', 'consensus'):
                rows = {r['group']: r for r in errors
                        if r['seed'] == t['seed'] and r['model'] == key}
                overall = rows.pop('all')
                if key == 'cohorts':
                    self.assertEqual((overall['eta'], overall['alpha']), (t['eta'], t['alpha']))
                self.assertEqual(set(rows), {'small', 'medium', 'large'})
                self.assertEqual(sum(int(r['pupils']) for r in rows.values()), 3890)
                for field, power in (('rmse', 2), ('mae', 1)):
                    pooled = sum(float(r[field])**power*int(r['pupils']) for r in rows.values())
                    self.assertAlmostEqual(pooled/3890, float(overall[field])**power)


if __name__ == '__main__':
    unittest.main()
