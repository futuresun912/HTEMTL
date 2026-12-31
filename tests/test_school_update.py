"""Calibration paths, shared work, fold isolation and matched controls."""
import csv
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.school import school_update as study
from experiments.school.school_centered import WithinSchool, candidates
from experiments.school.school_cohorts import _adjust, _folds, _sums


class UpdateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1710)
        xs, ys = [], []
        for j, n in enumerate((12, 15, 22, 34)):
            x = np.column_stack((np.eye(3)[np.arange(n) % min(3, j+1)], rng.normal(size=(n, 2))))
            xs.append(x)
            ys.append(j + 2*x[:, -1] + .2*x[:, 0] + rng.normal(size=n))
        self.train = xs, ys

    def test_batched_validation_matches_individual_models(self):
        x, y, xv, yv, tasks = next(_folds(*self.train))
        data = WithinSchool(x, y)
        fits = list(candidates(data, power=1.))
        stats = _sums(x, y)
        pars = study._parameters(data, stats, fits)
        grid = study._errors(pars, xv, yv, tasks)
        self.assertEqual(grid.shape, (15, 2, len(study.PENALTIES)))
        for i, (_, _, w) in enumerate(fits):
            a, b = data.raw_parameters(w)
            for switch in (0, 1):
                offset = b + switch*pars[-1]
                effects = _adjust(stats, a, offset, study.PENALTIES)
                for j, extra in enumerate(effects):
                    updated = a.copy()
                    updated[:3] += extra.T
                    residuals = []
                    for t in range(len(x)):
                        subset = tasks == t
                        residuals.extend(xv[subset] @ updated[:, t] + offset[t] - yv[subset])
                    expected = np.sqrt(np.mean(np.square(residuals)))
                    self.assertAlmostEqual(grid[i, switch, j], expected, places=12)

    def test_no_reuse_of_held_out_labels(self):
        best, grid = study.select(self.train)
        for name, key in best.items():
            self.assertEqual(len(grid[name]), 54)
            self.assertEqual(grid[name][key], min(grid[name].values()))
        predictors = study.refit(self.train, best)
        x = [a[:3] for a in self.train[0]]

        def evaluate(value):
            fake = x, [np.full(len(a), value) for a in x]
            with patch.object(study, "load_school", return_value=(self.train, fake)):
                return study._updated(None, 1)

        rows = evaluate(0.)
        modified = evaluate(1.e6)
        self.assertEqual(len(rows), 11)
        for row, alt in zip(rows, modified, strict=True):
            self.assertEqual(row[:6] + row[8:], alt[:6] + alt[8:])
            self.assertNotEqual(row[6], alt[6])
            if row[8] == "calibrated" and row[1] != study.MATCHED:
                a, b = predictors[row[1]]
                pred = np.concatenate([z @ w + c for z, w, c in zip(x, a.T, b, strict=True)])
                assert_allclose(row[6:8], [np.sqrt(np.mean(pred**2)), np.abs(pred).mean()])

    def test_equal_weights_reproduce_existing_centered_path(self):
        data = WithinSchool(*self.train)
        for old, new in zip(candidates(data), candidates(data, power=0.), strict=True):
            self.assertEqual(old[:2], new[:2])
            assert_array_equal(old[2], new[2])
        with self.assertRaises(ValueError):
            list(candidates(data, power=np.inf))

    def test_matched_archive(self):
        with (RESULTS / "school_update.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 15*len(study.SEEDS))
        for seed in study.SEEDS:
            pair = {(r["pipeline"], r["model"]): r for r in rows if int(r["seed"]) == seed}
            self.assertEqual(len(pair), 15)
            deep = pair["calibrated", study.DEEP]
            control = pair["calibrated", study.MATCHED]
            for key in ("lam", "gamma", "beta", "shift", "alpha"):
                self.assertEqual(deep[key], control[key])
            for (pipe, name), row in pair.items():
                if pipe == "plain":
                    base = float(row["cv_rmse"])
                    self.assertLessEqual(float(pair["calibrated", name]["cv_rmse"]), base)
                    self.assertEqual((row["shift"], row["alpha"]), ("0", "inf"))
