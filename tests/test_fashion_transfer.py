from itertools import combinations
import unittest

import numpy as np

from experiments.images.fashion_transfer import direct, pair_rows, score_features


class TransferTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.x = rng.normal(size=(16, 12))
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.y = np.arange(12) % 10

    def test_loo_equals_explicit_refits(self):
        loo, _ = score_features(self.x[:12], self.y, self.x[12:])
        for i in range(12):
            keep = np.arange(12) != i
            train = self.x[:12][keep]
            diff = train[:, None] - train[None, :]
            gram = np.exp(-3 * (diff**2).sum(2)) + .5 * np.eye(11)
            cross = np.exp(-3 * ((train - self.x[i])**2).sum(1))
            refit = cross @ np.linalg.solve(gram, np.eye(10)[self.y[keep]])
            np.testing.assert_allclose(loo[i], refit, atol=1e-12)

    def test_own_label_and_other_evaluation_rows_have_no_effect(self):
        a, b = score_features(self.x[:12], self.y, self.x[12:])
        labels = self.y.copy()
        labels[5] = 4
        changed, _ = score_features(self.x[:12], labels, self.x[12:])
        np.testing.assert_allclose(changed[5], a[5], atol=1e-12)
        c, d = score_features(self.x[:12], self.y, self.x[12:13])
        np.testing.assert_allclose(c, a, atol=1e-12)
        np.testing.assert_allclose(d[0], b[0], atol=1e-12)

    def test_baseline_uses_correct_pair_order(self):
        pair_ids = np.array(list(combinations(range(10), 2)))
        scores = np.eye(10)[pair_ids]
        self.assertEqual(direct(pair_rows(scores)), (0., 1.))
        self.assertEqual(direct(pair_rows(-scores)), (1., 0.))


if __name__ == '__main__':
    unittest.main()
