"""Nuclear-norm HTEMTL and pHTEMTL, Eqs. (9) and (12) of Jin et al. (2023).

X and y are sequences of samples-by-features arrays and label vectors, one
pair per task. Loss is a sum of per-task means. No intercept is added.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata


@dataclass(frozen=True)
class FactorMap:
    """A square operator represented as left @ right.T."""
    left: np.ndarray
    right: np.ndarray
    __array_priority__ = 1000

    @property
    def shape(self):
        return len(self.left), len(self.right)

    def __matmul__(self, x):
        return self.left @ (self.right.T @ x)

    def __rmatmul__(self, x):
        return (x @ self.left) @ self.right.T

    def dense(self, max_entries=10_000_000):
        if len(self.left) * len(self.right) > max_entries:
            raise MemoryError("Map too large. Multiply the factors directly with @")
        return self.left @ self.right.T


@dataclass(frozen=True)
class Model:
    W: np.ndarray          # W_m, the predictor
    Z: tuple
    L: tuple
    W1: np.ndarray
    objective: float
    nit: int
    converged: bool

    def reconstruct(self):
        """Rebuild W_m from W_1 using the first m-1 learned maps."""
        w = self.W1
        for z, l in zip(self.Z[:-1], self.L[:-1]):
            w = w @ z + l @ w
        return w


def _prepare(X, y, regression):
    if len(X) != len(y) or not len(X):
        raise ValueError("Provide one X and one y per task")
    xs = [np.asarray(a, dtype=float) for a in X]
    ys = [np.asarray(b, dtype=float).reshape(-1) for b in y]
    d = xs[0].shape[-1] if xs[0].ndim == 2 else 0
    for i, (a, b) in enumerate(zip(xs, ys)):
        if (not d or not len(b) or a.shape != (len(b), d)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError(f"Invalid observations for task {i}")
        if not regression:
            if not (np.isin(b, [0, 1]).all() or np.isin(b, [-1, 1]).all()):
                raise ValueError("Use binary labels 0/1 or -1/+1")
            ys[i] = np.where(b > 0, 1., -1.)
    return xs, ys


class _Loss:
    """Fast batched classification and sufficient statistics for regression."""

    def __init__(self, X, y, regression):
        xs, ys = _prepare(X, y, regression)
        self.shape = xs[0].shape[1], len(xs)
        self.regression = regression
        if regression:
            self.gram = np.stack([a.T @ a / len(b) for a, b in zip(xs, ys)])
            self.xy = np.stack([a.T @ b / len(b) for a, b in zip(xs, ys)]).T
            self.yy = np.array([(b @ b) / len(b) for b in ys])
            self.const = sum(self.yy) * .5
        else:
            # Group equal sample counts. No padding for imbalanced tasks.
            groups = {}
            for i, b in enumerate(ys):
                groups.setdefault(len(b), []).append(i)
            self.batches = []
            for n, idx in groups.items():
                # Write each task directly into its final batch. A list
                # followed by stack would duplicate the largest batch.
                signed = np.empty((len(idx), n, self.shape[0]), dtype=float)
                for row, i in enumerate(idx):
                    np.multiply(xs[i], -ys[i][:, None], out=signed[row])
                self.batches.append((np.asarray(idx), signed, n))

    def __call__(self, W):
        if self.regression:
            gw = (self.gram @ W.T[..., None])[..., 0].T
            return self.const + np.sum(W * (.5 * gw - self.xy)), gw - self.xy
        value = 0.
        grad = np.empty_like(W)
        for idx, A, n in self.batches:
            z = A @ W[:, idx].T[..., None]
            value += np.logaddexp(0., z).sum() / n
            grad[:, idx] = (A.transpose(0, 2, 1) @ expit(z))[..., 0].T / n
        return value, grad


def _minimize(f, x, max_iter, *, gtol=1e-6):
    return minimize(f, x.ravel(), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=max_iter, ftol=1e-10, gtol=gtol, maxcor=8))


def _ridge(loss, beta, max_iter):
    if isinstance(loss, _SharedLoss) and loss.regression:
        return loss.ridge(beta)
    if loss.regression:
        A = loss.gram + beta * np.eye(loss.shape[0])
        return np.linalg.solve(A, loss.xy.T[..., None])[..., 0].T

    def fn(x):
        value, g = loss(x.reshape(loss.shape))
        return value + .5 * beta * (x @ x), g.ravel() + beta * x

    return _minimize(fn, np.zeros(loss.shape), max_iter,
                     gtol=getattr(loss, "gtol", 1e-6)).x.reshape(loss.shape)


class PreparedTasks:
    """Prepare a single training fold once. Do not share between folds.

    Regression stores per-task Gram matrices and right-hand sides. Binary
    classification stores signed feature batches. Neither retains the inputs.
    """
    def __init__(self, X, y, regression=False):
        self.loss = _Loss(X, y, regression)

    def reweighted(self, weights):
        """Copy per-task regression statistics with positive loss multipliers.

        The result is equivalent to multiplying each task's design and
        response by sqrt(weight). Weights are relative to the current
        object, with no implicit normalization or change to penalties.
        """
        loss = self.loss
        if not isinstance(loss, _Loss) or not loss.regression:
            raise ValueError("Use separate regression tasks for reweighting")
        if np.iscomplexobj(weights):
            raise ValueError("Expected real weights")
        w = np.asarray(weights, dtype=float)
        if w.shape != (loss.shape[1],) or not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Expected one finite positive weight per task")
        result = copy(self)
        result.loss = out = copy(loss)
        with np.errstate(over="ignore", invalid="ignore"):
            out.gram = loss.gram * w[:, None, None]
            out.xy = loss.xy * w
            out.yy = loss.yy * w
            out.const = sum(out.yy) * .5
        if not (np.isfinite(out.gram).all() and np.isfinite(out.xy).all()
                and np.isfinite(out.const)):
            raise ValueError("Nonfinite weighted statistics. Rescale the input.")
        return result

    def stl(self, beta=.01, max_iter=80):
        """Return independent logistic/ridge weights for these tasks."""
        if not np.isfinite(beta) or beta <= 0 or max_iter < 1:
            raise ValueError("Use a positive beta and iteration limit")
        return _ridge(self.loss, beta, max_iter)

    def fit(self, lam=.1, gamma=.01, beta=.01, hidden=True, depth=1,
            phi=1., max_iter=80, init=None, *, compact=False):
        """Use the same hyperparameters and initialization as fit()."""
        return _fit(self.loss, lam, gamma, beta, hidden, depth, phi, max_iter, init, compact)


class _SharedLoss:
    """One design and one matrix product per forward or backward pass."""

    def __init__(self, X, Y, regression, gtol=1e-6):
        if not np.isscalar(gtol) or not np.isfinite(gtol) or gtol < 0:
            raise ValueError("Use a finite nonnegative gradient tolerance")
        self.gtol = gtol
        x, y = np.asarray(X, float), np.asarray(Y, float)
        if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or len(x) != len(y)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("Expected finite n-by-d X and n-by-T Y with matching rows")
        self.shape = x.shape[1], y.shape[1]
        self.regression = regression
        self.tall = len(x) >= x.shape[1]
        if regression and self.tall:
            self.gram = (x.T @ x) / len(x)
            self.xy = (x.T @ y) / len(x)
            self.const = .5 * np.sum(y*y) / len(x)
            return
        self.x = x.copy(order="C")
        if regression:
            self.y = y.copy()
        else:
            valid = np.isin(y, (0, 1)).all(axis=0) | np.isin(y, (-1, 1)).all(axis=0)
            if not valid.all():
                raise ValueError("Use binary labels 0/1 or -1/+1 within each task")
            self.y = np.where(y > 0, -1., 1.)

    def ridge(self, beta):
        if self.tall:
            return np.linalg.solve(self.gram + beta * np.eye(self.shape[0]), self.xy)
        gram = self.x @ self.x.T
        gram.flat[::len(gram)+1] += beta * len(gram)
        return self.x.T @ np.linalg.solve(gram, self.y)

    def __call__(self, W):
        if self.regression and self.tall:
            gw = self.gram @ W
            return self.const + np.sum(W * (.5 * gw - self.xy)), gw - self.xy
        z = self.x @ W
        if self.regression:
            z -= self.y
            value = .5 * np.sum(z*z)
        else:
            z *= self.y
            value = np.logaddexp(0., z).sum()
            expit(z, out=z)
            z *= self.y
        return value / len(z), (self.x.T @ z) / len(z)


class SharedTasks(PreparedTasks):
    """For n-by-d X shared by all tasks and fully observed n-by-T targets.

    Supports the same stl() and fit() calls as PreparedTasks. Caller
    changes to X or Y after preparation do not affect subsequent fits.
    For missing labels or different rows use PreparedTasks instead.
    Set gtol=0 to disable the coordinate-dependent gradient cutoff while
    retaining the relative function tolerance and iteration cap.
    """
    def __init__(self, X, Y, regression=False, *, gtol=1e-6):
        self.loss = _SharedLoss(X, Y, regression, gtol)


def stl(X, y, beta=.01, regression=False, max_iter=80):
    """Return independent logistic/ridge weights for warm starts and baselines."""
    return PreparedTasks(X, y, regression).stl(beta, max_iter)


def _profile(W, lam, gamma):
    """Terminal HTE objective, envelope gradient and optimal spectral shrinkage."""
    u, s, vt = np.linalg.svd(W, full_matrices=False)
    residual = (gamma / lam) / np.maximum(s*s, gamma / lam)
    q = 1. - residual
    value = .5 * lam * np.sum((s * residual)**2) + gamma * q.sum()
    grad = (u * (lam * s * residual**2)) @ vt
    return value, grad, u, vt.T, q


def _envelope(W, lam, gamma):
    """Use the smaller Gram matrix. Inactive directions need no eigenvectors."""
    X = W if len(W) >= W.shape[1] else W.T
    sq, v = np.linalg.eigh(X.T @ X)
    threshold = gamma / lam
    active = sq > threshold
    residual = threshold / np.maximum(sq, threshold)
    value = .5 * lam * np.dot(sq, residual**2) + gamma * (1. - residual).sum()
    basis = v[:, active]
    grad = lam * (X + ((X @ basis) * (residual[active]**2 - 1.)) @ basis.T)
    return value, grad if X is W else grad.T


def _terminal(W, lam, gamma, hidden, compact=False):
    _, _, u, v, q = _profile(W, lam, gamma)
    share = .5 if hidden else 0.
    if compact:
        def factors(basis, weights):
            nz = weights > 0.
            return FactorMap(basis[:, nz] * weights[nz], basis[:, nz])
        return factors(v, (1.-share)*q), factors(u, share*q)
    return (v * ((1. - share) * q)) @ v.T, (u * (share * q)) @ u.T


def _unpack(x, shape, depth, hidden):
    d, t = shape
    r = min(d, t)
    W = x[:d*t].reshape(d, t)
    offset = d*t
    blocks = []
    for _ in range(depth - 1):
        factors = []
        for n in ([t, t, d, d] if hidden else [t, t]):
            factors.append(x[offset:offset+n*r].reshape(n, r))
            offset += n*r
        blocks.append(factors)
    return W, blocks


def _initial(shallow, depth, hidden):
    # Rebalance PSD factors and seed null directions in the thin SVD basis.
    # Two zero columns in A and B would be a stationary point of AB'.
    W = shallow.W
    u, _, vt = np.linalg.svd(W, full_matrices=False)
    parts = [W.ravel()]
    for _ in range(depth - 1):
        for basis, M in [(vt.T, shallow.Z[0]), (u, shallow.L[0])][:2 if hidden else 1]:
            weights = np.sum(basis * (M @ basis), axis=0)
            init = basis * np.sqrt(np.maximum(weights, 1.e-4))
            parts.extend([init.ravel(), init.ravel()])
    return np.concatenate(parts)


def _chain(W, blocks):
    values = [W]
    for block in blocks:
        A, B = block[:2]
        next_W = (W @ A) @ B.T
        if len(block) == 4:
            C, D = block[2:]
            next_W += C @ (D.T @ W)
        values.append(next_W)
        W = next_W
    return values


def _objective(x, loss, lam, gamma, beta, depth, phi, hidden):
    W, blocks = _unpack(x, loss.shape, depth, hidden)
    values = _chain(W, blocks)
    pred = values[-1]
    value, g = loss(pred)
    last, dlast = _envelope(pred, lam / phi**(depth-1), gamma / phi**(depth-1))
    g += dlast
    value += last + .5 * beta * np.sum(W**2)
    grads = [None] * len(blocks)
    for i in reversed(range(len(blocks))):
        P, Q = values[i:i+2]
        a, b = lam / phi**i, gamma / phi**i
        r = P - Q
        value += .5 * a * np.sum(r*r) + .5 * b * sum(np.sum(f*f) for f in blocks[i])
        h = g - a*r
        A, B = blocks[i][:2]
        # Differentiate Q = (P A) B' + C (D' P) through both products.
        hb = h @ B
        block_grad = [P.T @ hb + b*A, h.T @ (P @ A) + b*B]
        g = a*r + hb @ A.T
        if hidden:
            C, D = blocks[i][2:]
            block_grad.extend([h @ (P.T @ D) + b*C, P @ (h.T @ C) + b*D])
            g += D @ (C.T @ h)
        grads[i] = block_grad
    flat = [(g + beta*W).ravel()] + [v.ravel() for group in grads for v in group]
    return value, np.concatenate(flat)


def fit(X, y, lam=.1, gamma=.01, beta=.01, hidden=True, depth=1,
        phi=1., max_iter=80, init=None, regression=False, *, compact=False):
    """Fit Eq. (9) at depth one or Eq. (12) at any larger depth.

    Optional init is a d-by-T matrix for depth one or a shallow Model for
    deeper fits. Use corresponding hyperparameters and hidden setting for
    pretraining. Prediction always uses W_m. No validation/test data required.
    With compact=True each Z and L is a FactorMap. Multiplication with @
    works on either side and dense() reconstructs a small map if needed.
    """
    return PreparedTasks(X, y, regression).fit(lam, gamma, beta, hidden, depth,
                                               phi, max_iter, init, compact=compact)


def _fit(loss, lam, gamma, beta, hidden, depth, phi, max_iter, init, compact):
    if (not isinstance(depth, (int, np.integer)) or depth < 1 or max_iter < 1
            or any(not np.isfinite(p) or p <= 0 for p in (lam, gamma, beta, phi))):
        raise ValueError("Use positive hyperparameters, depth and iteration limit")
    if depth == 1:
        x = _ridge(loss, beta, max_iter) if init is None else np.asarray(init, float)
        if x.shape != loss.shape or not np.isfinite(x).all():
            raise ValueError("Invalid initial weights")
    else:
        if init is None:
            init = _fit(loss, lam, gamma, beta, hidden, 1, 1., max_iter, None, compact)
        if not isinstance(init, Model) or len(init.Z) != 1 or init.W.shape != loss.shape:
            raise ValueError("Use a fitted shallow model as the progressive warm start")
        x = _initial(init, depth, hidden)

    def fn(z):
        return _objective(z, loss, lam, gamma, beta, depth, phi, hidden)

    result = _minimize(fn, x, max_iter, gtol=getattr(loss, "gtol", 1e-6))
    if not np.isfinite(result.fun):
        raise ArithmeticError("Non-finite objective")
    W, blocks = _unpack(result.x, loss.shape, depth, hidden)
    pred = _chain(W, blocks)[-1]
    Z, L = [], []
    for block in blocks:
        if compact:
            Z.append(FactorMap(*block[:2]))
            empty = W[:, :0]
            L.append(FactorMap(*block[2:]) if hidden else FactorMap(empty, empty))
        else:
            Z.append(block[0] @ block[1].T)
            L.append(block[2] @ block[3].T if hidden else np.zeros((len(W), len(W))))
    scale = phi**(depth-1)
    z, l = _terminal(pred, lam / scale, gamma / scale, hidden, compact)
    Z.append(z)
    L.append(l)
    return Model(pred, tuple(Z), tuple(L), W, float(result.fun), result.nit,
                 bool(result.success))


def metrics(X, y, W, regression=False):
    """Pooled ER and macro ROC AUC, or pooled RMSE and MAE."""
    xs, ys = _prepare(X, y, regression)
    if W.shape != (xs[0].shape[1], len(xs)):
        raise ValueError("Invalid weight shape")
    scores = [a @ w for a, w in zip(xs, W.T)]
    if regression:
        err = np.concatenate(scores) - np.concatenate(ys)
        return np.sqrt(np.mean(err**2)), np.mean(np.abs(err))
    # Compute midranks together for equal sample counts. With varying
    # counts avoid padding, which would affect ties and class balance.
    batches = {}
    for i, b in enumerate(ys):
        batches.setdefault(len(b), []).append(i)
    errors = 0
    auc = np.empty(len(ys))
    for size, idx in batches.items():
        pos = np.stack([ys[i] for i in idx]) > 0
        n = pos.sum(axis=1)
        if np.any((n == 0) | (n == size)):
            raise ValueError("AUC requires both classes per evaluation task")
        values = np.stack([scores[i] for i in idx])
        errors += np.count_nonzero((values >= 0) != pos)
        rank_sum = (rankdata(values, axis=1) * pos).sum(axis=1)
        auc[idx] = (rank_sum - .5*n*(n+1)) / (n*(size-n))
    return errors / sum(map(len, ys)), np.mean(auc)
