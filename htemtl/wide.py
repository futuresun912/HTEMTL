"""Training-only orthonormal coordinates for very wide HTEMTL problems."""
import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular
from scipy.linalg.lapack import dpocon

from htemtl.model import FactorMap, Model, _Loss, _SharedLoss, _fit, _prepare, _real_array, _ridge


class _Regression:
    """Apply the squared loss directly and solve small per-task dual systems."""

    def __init__(self, xs, ys):
        self.shape = (xs[0].shape[1], len(xs))
        self.xs, self.ys = xs, [b.copy() for b in ys]

    def __call__(self, w):
        value, g = 0., np.empty_like(w)
        for t, (x, y) in enumerate(zip(self.xs, self.ys)):
            r = x @ w[:, t] - y
            value += .5 * (r @ r) / len(y)
            g[:, t] = x.T @ r / len(y)
        return value, g

    def ridge(self, beta):
        out = np.empty(self.shape)
        for t, (x, y) in enumerate(zip(self.xs, self.ys)):
            a = x @ x.T
            a.flat[::len(y)+1] += beta * len(y)
            out[:, t] = x.T @ np.linalg.solve(a, y)
        return out


class WideTasks:
    """Reuse a fold's orthonormal coordinates and return compact models.

    The total sample count must be smaller than the feature count.
    Use PreparedTasks for tall inputs or externally supplied initializations.
    """

    def __init__(self, X, y, regression=False):
        xs, ys = _prepare(X, y, regression)
        sizes = [len(x) for x in xs]
        n = sum(sizes)
        if n >= xs[0].shape[1]:
            raise ValueError("Use PreparedTasks when sample count >= feature count")
        r = self._coordinates(np.vstack(xs))
        projected = np.split(r, np.cumsum(sizes)[:-1])
        self._loss = (_Regression(projected, ys) if regression
                      else _Loss(projected, ys, False))

    def _coordinates(self, x):
        """Factor an owned copy of the training design, never the caller's array."""
        # X = R Q.T with orthonormal Q. For well-conditioned row Grams
        # apply Q = X.T R^(-T) lazily, only to thin final factors.
        try:
            gram = x @ x.T
            r = cholesky(gram, lower=True)
            rcond, info = dpocon(r, np.linalg.norm(gram, 1), uplo="L")
            if info or not np.isfinite(rcond) or rcond < 1.e-5:
                raise np.linalg.LinAlgError("Poorly conditioned row Gram")
            self._basis, self._triangular = x.T, r
        except np.linalg.LinAlgError:
            # Keep all n coordinates even for duplicate observations.
            self._basis, upper = qr(x.T, mode="economic", overwrite_a=True)
            self._triangular, r = None, upper.T
        return r

    def _lift(self, a):
        if self._triangular is not None and a.shape[1]:
            a = solve_triangular(self._triangular, a, lower=True, trans="T")
        return self._basis @ a

    def _start(self, beta, max_iter):
        if not np.isfinite(beta) or beta <= 0 or max_iter < 1:
            raise ValueError("Use a positive beta and iteration limit")
        if isinstance(self._loss, _Regression):
            return self._loss.ridge(beta)
        return _ridge(self._loss, beta, max_iter)

    def stl(self, beta=.01, max_iter=80):
        """Independent weights in the original feature space."""
        return self._lift(self._start(beta, max_iter))

    def fit(self, lam=.1, gamma=.01, beta=.01, hidden=True, depth=1,
            phi=1., max_iter=80):
        """Automatic pretraining and compact factor output at every depth."""
        if not isinstance(depth, (int, np.integer)) or depth < 1:
            raise ValueError("Expected a positive integer depth")
        start = self._start(beta, max_iter)
        if depth > 1:
            start = _fit(self._loss, lam, gamma, beta, hidden, 1, 1., max_iter, start, True)
        m = _fit(self._loss, lam, gamma, beta, hidden, depth, phi, max_iter, start, True)
        maps = tuple(FactorMap(self._lift(a.left), self._lift(a.right)) for a in m.L)
        w = self._lift(m.W)
        w1 = w if depth == 1 else self._lift(m.W1)
        return Model(w, m.Z, maps, w1, m.objective, m.nit, m.converged)


class SharedWideTasks(WideTasks):
    """Use the row space of a single dense common design for every task.

    X must have more columns than rows. Y is a complete n-by-T matrix.
    The compact model and predictions are in original feature coordinates.
    """
    def __init__(self, X, Y, regression=False, *, gtol=1e-6):
        if np.iscomplexobj(X):
            raise ValueError("Expected real data")
        x = np.array(X, dtype=float, copy=True, order="C")
        y = _real_array(Y)
        if (x.ndim != 2 or not x.size or x.shape[1] <= len(x)
                or y.ndim != 2 or not y.size or len(x) != len(y)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Use finite aligned matrices X (n by d, n < d) and Y (n by T)")
        self._loss = _SharedLoss(self._coordinates(x), y, regression, gtol)
