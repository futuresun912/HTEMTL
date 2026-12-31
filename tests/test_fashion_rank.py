import unittest
from dataclasses import replace

import numpy as np

from experiments.images.fashion_rank import PENALTY, STEPS, embedding, fit_all, fit_pair
from htemtl.model import PreparedTasks
from experiments.images.image_experiment import tasks


class RankStudyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(345)
        self.train, self.valid = tasks([rng.normal(size=(4, n, 12)) for n in (10, 14)])

    def test_projection_ignores_unrelated_held_out_rows(self):
        x = np.random.default_rng(9).normal(size=(40, 28))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        train, held = embedding(x[:30], x, rank=11)
        alternate, single = embedding(x[:30], x[-1:], rank=11)
        np.testing.assert_allclose(train.mean(axis=0), 0., atol=1.e-10)
        np.testing.assert_allclose(train, alternate, atol=1.e-10)
        np.testing.assert_allclose(held[-1:], single, atol=1.e-10)
        np.testing.assert_allclose(held[:30], train, atol=1.e-10)

    def test_validation_can_only_change_stl(self):
        x, y = self.valid
        first = list(fit_all(self.train, self.valid))
        second = list(fit_all(self.train, (x, -y)))
        self.assertEqual([r[0] for r in first], ['STL', 'HTEMTL', 'pHTEMTL', 'pHTEMTL-L0'])
        for (name, w1, hp), (_, w2, _) in zip(first[1:], second[1:]):
            self.assertEqual(hp, PENALTY)
            np.testing.assert_allclose(w1, w2, atol=1.e-10)

    def test_reused_start_and_control(self):
        problem = PreparedTasks(*self.train)
        w = problem.stl(beta=.1, max_iter=50)
        fitted = dict(fit_pair(problem, w, PENALTY, control=True))
        base = problem.fit(*PENALTY, init=w, max_iter=STEPS)
        off = replace(base, Z=(2*base.Z[0],), L=(np.zeros_like(base.L[0]),))
        np.testing.assert_allclose(base.W @ base.Z[0] + base.L[0] @ base.W,
                                   off.W @ off.Z[0], atol=1.e-10)
        for key, start, hidden in [('pHTEMTL', base, True), ('pHTEMTL-L0', off, False)]:
            model = problem.fit(*PENALTY, depth=2, hidden=hidden, init=start, max_iter=STEPS)
            np.testing.assert_allclose(fitted[key], model.W, atol=1.e-10)


if __name__ == '__main__':
    unittest.main()
