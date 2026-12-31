"""Nuclear-norm HTEMTL and pHTEMTL, Eqs. (9) and (12) of Jin et al. (2023).

X and y are sequences of samples-by-features arrays and label vectors, one
pair per task. Loss is a sum of per-task means. No intercept is added.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.linalg import norm
from scipy.linalg.lapack import dsyevr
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


def _real_array(a):
    values = np.asarray(a)
    if values.dtype.kind == "c":
        raise ValueError("Expected real data")
    return np.asarray(values, dtype=float)


def _prepare(X, y, regression):
    if len(X) != len(y) or not len(X):
        raise ValueError("Provide one X and one y per task")
    xs = [_real_array(a) for a in X]
    ys = [_real_array(b) for b in y]
    d = xs[0].shape[-1] if xs[0].ndim == 2 else 0
    for i, (a, b) in enumerate(zip(xs, ys)):
        if b.ndim == 2 and 1 in b.shape:
            b = ys[i] = b.reshape(-1)
        if b.ndim != 1:
            raise ValueError(f"Expected one target vector for task {i}")
        if (not d or not len(b) or a.shape != (len(b), d)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError(f"Invalid observations for task {i}")
        if not regression:
            if not (np.isin(b, [0, 1]).all() or np.isin(b, [-1, 1]).all()):
                raise ValueError("Use binary labels 0/1 or -1/+1")
            ys[i] = np.where(b > 0, 1., -1.)
    return xs, ys


def _logistic(z, axis=None, *, gradient=True):
    """Sum softplus and overwrite the private margins with their derivatives.

    For whole blocks within the float64 exponential range, compute exp(z)
    once. A large positive margin requires a stable evaluation, and tiny
    blocks cost less without a range check. Padding uses z = -inf.
    """
    fast = z.size >= 256 and z.dtype == np.float64 and z.max() <= 700.
    if not gradient:
        if fast:
            np.exp(z, out=z)
            np.log1p(z, out=z)
        else:
            np.logaddexp(0., z, out=z)
        return z.sum(axis=axis)
    if fast:
        np.exp(z, out=z)
        value = np.log1p(z).sum(axis=axis)
        np.divide(z, 1. + z, out=z)
    else:
        value = np.logaddexp(0., z).sum(axis=axis)
        expit(z, out=z)
    return value


class _Loss:
    """Fast batched classification and sufficient statistics for regression."""

    def __init__(self, X, y, regression):
        xs, ys = _prepare(X, y, regression)
        self.shape = xs[0].shape[1], len(xs)
        self.regression = regression
        # Tasks sharing a sample count can use a single batched product.
        groups = {}
        dense = []
        for i, b in enumerate(ys):
            if regression and 2 * len(b) >= self.shape[0]:
                dense.append(i)
            else:
                groups.setdefault(len(b), []).append(i)

        if regression:
            # When 2 n < d, multiplying by X and X.T needs fewer operations
            # than a feature Gram. Retain one owned copy of those rows only.
            self._rows = [(np.asarray(idx), np.stack([xs[i] for i in idx]),
                           np.stack([ys[i] for i in idx])) for idx in groups.values()]
            self._dense = np.asarray(dense, dtype=int)
            self._gram = np.empty((len(dense), self.shape[0], self.shape[0]))
            for dest, i in zip(self._gram, dense):
                np.matmul(xs[i].T, xs[i], out=dest)
                dest /= len(ys[i])
            self.xy = np.stack([a.T @ b / len(b) for a, b in zip(xs, ys)]).T
            self.yy = np.array([(b @ b) / len(b) for b in ys])
            self.const = sum(self.yy) * .5
            self._dense_const = sum(self.yy[self._dense]) * .5
        else:
            self._binary_batches(groups, xs, ys)

    def _binary_batches(self, groups, xs, ys):
        # Small, uneven tasks can cost more in Python calls than in BLAS.
        # Merge nearby sizes, allowing at most one extra row per eight.
        # Leave large tasks and already homogeneous batches unpadded.
        d = self.shape[0]
        bins = []
        count = 0
        for n in sorted(groups):
            if (not bins or 8*n > 9*bins[-1][0]
                    or (count + len(groups[n])) * n*d > 65_536):
                bins.append([])
                count = 0
            bins[-1].append(n)
            count += len(groups[n])

        exact = {}  # original-size views for curvature and line searches
        self._blocks = []
        for sizes in bins:
            width = sizes[-1]
            ids = np.array([i for n in sizes for i in groups[n]])
            signed = np.empty((len(ids), width, d))
            for row, i in zip(signed, ids):
                n = len(ys[i])
                np.multiply(xs[i], -ys[i][:, None], out=row[:n])
                if n < width:
                    row[n:] = 0.
            if len(sizes) == 1:
                exact[width] = ids, signed, width
                self._blocks.append((ids, signed, width, None))
            else:
                counts = np.array([len(ys[i]) for i in ids])
                padding = np.arange(width) >= counts[:, None]
                self._blocks.append((ids, signed, counts, padding))
                start = 0
                for n in sizes:
                    end = start + len(groups[n])
                    exact[n] = ids[start:end], signed[start:end, :n], n
                    start = end
        self.batches = [exact[n] for n in groups]
        if len(bins) == len(groups):
            # Preserve summation order when no groups were combined.
            self._blocks = [(*batch, None) for batch in self.batches]

    @property
    def gram(self):
        """Materialize all feature Grams only on explicit request, e.g. School."""
        if not self._rows:
            return self._gram
        d, t = self.shape
        out = np.empty((t, d, d))
        out[self._dense] = self._gram
        for idx, x, _ in self._rows:
            for i, a in zip(idx, x):
                np.matmul(a.T, a, out=out[i])
                out[i] /= len(a)
        return out

    def ridge(self, beta):
        # The private copies of the systems may be shifted in place.
        d, t = self.shape
        weights = np.empty((t, d))
        if len(self._dense):
            a = self._gram.copy()
            a.reshape(len(a), -1)[:, ::d+1] += beta
            rhs = self.xy.T[self._dense, :, None]
            weights[self._dense] = np.linalg.solve(a, rhs)[..., 0]
        for idx, x, y in self._rows:
            n = x.shape[1]
            xt = x.transpose(0, 2, 1)
            a = x @ xt
            a.reshape(len(a), -1)[:, ::n+1] += n * beta
            weights[idx] = (xt @ np.linalg.solve(a, y[..., None]))[..., 0]
        return weights.T

    def _squared(self, W):
        if not self._rows:
            gw = (self._gram @ W.T[..., None])[..., 0].T
            return self.const + np.sum(W * (.5 * gw - self.xy)), gw - self.xy
        # Use residuals directly on the wide tasks. This also avoids the
        # subtraction of nearly equal quadratic forms at very small errors.
        value = self._dense_const
        grad = np.empty_like(W, dtype=np.result_type(W, self.xy))
        if len(self._dense):
            w = W.T[self._dense]
            gw = (self._gram @ w[..., None])[..., 0]
            xy = self.xy.T[self._dense]
            value += np.sum(w * (.5 * gw - xy))
            grad[:, self._dense] = (gw - xy).T
        for idx, x, y in self._rows:
            r = x @ W.T[idx, :, None]
            r[..., 0] -= y
            value += .5 * np.sum(r*r) / x.shape[1]
            grad[:, idx] = (x.transpose(0, 2, 1) @ r)[..., 0].T / x.shape[1]
        return value, grad

    def __call__(self, W):
        if self.regression:
            return self._squared(W)
        value = 0.
        grad = np.empty_like(W)
        for idx, A, n, padding in self._blocks:
            z = A @ W[:, idx].T[..., None]
            if padding is None:
                value += _logistic(z) / n
            else:
                # softplus(-inf) = sigmoid(-inf) = 0. Each task keeps
                # its own denominator, even when the arrays share a width.
                z[..., 0][padding] = -np.inf
                value += (_logistic(z[..., 0], axis=1) / n).sum()
            grad[:, idx] = (A.transpose(0, 2, 1) @ z)[..., 0].T / n
        return value, grad


def _minimize(f, x, max_iter, *, gtol=1e-6):
    return minimize(f, x.ravel(), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=max_iter, ftol=1e-10, gtol=gtol, maxcor=8))


def _ridge(loss, beta, max_iter):
    if loss.regression:
        return loss.ridge(beta)

    def fn(x):
        value, g = loss(x.reshape(loss.shape))
        return value + .5 * beta * (x @ x), g.ravel() + beta * x

    return _minimize(fn, np.zeros(loss.shape), max_iter,
                     gtol=getattr(loss, "gtol", 1e-6)).x.reshape(loss.shape)


class PreparedTasks:
    """Prepare a single training fold once. Do not share between folds.

    Regression uses feature Grams for 2*n >= d and copied training rows
    with dual ridge solves for 2*n < d, separately for each task. Binary
    classification stores signed feature batches. Inputs are never aliased.
    For high feature counts use fit(..., compact=True) to avoid dense maps.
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
            out._gram = loss._gram * w[loss._dense, None, None]
            out.xy = loss.xy * w
            out.yy = loss.yy * w
            out.const = sum(out.yy) * .5
            out._dense_const = sum(out.yy[out._dense]) * .5
            out._rows = []
            for idx, x, y in loss._rows:
                scale = np.sqrt(w[idx, None])
                out._rows.append((idx, x * scale[..., None], y * scale))
        if not (np.isfinite(out._gram).all() and np.isfinite(out.xy).all()
                and np.isfinite(out.const)
                and all(np.isfinite(x).all() and np.isfinite(y).all()
                        for _, x, y in out._rows)):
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
        x, y = _real_array(X), _real_array(Y)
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
            value = _logistic(z)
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
    threshold = gamma / lam
    gram = X.T @ X
    # If a single coordinate carries much of the energy, few modes
    # usually survive. Trace subtraction is safe only if the threshold
    # is appreciable compared with the total energy. Otherwise use eigh.
    active = None
    d = len(gram)
    if 12 <= d <= 64 and len(X) >= 4*d and gram.dtype == np.float64:
        total = gram.trace()
        if total <= threshold:
            return .5 * lam * total, lam * W
        if (threshold >= 1.e-4 * total and total < 8.e307
                and gram.diagonal().max() >= .25 * total):
            # Twice the trace bounds the spectrum with rounding headroom.
            eig, vectors, count, _, info = dsyevr(gram, lower=1, range="V",
                                                 vl=threshold, vu=2.*total)
            if info == 0:
                if not count:
                    return .5 * lam * total, lam * W
                active = eig[:count]
                basis = vectors[:, :count]
    if active is None:
        sq, v = np.linalg.eigh(gram)
        residual = threshold / np.maximum(sq, threshold)
        value = .5 * lam * np.dot(sq, residual**2) + gamma * (1. - residual).sum()
        if sq[-1] <= threshold:
            return value, lam * W
        start = sq.searchsorted(threshold, side="right")
        basis = np.asfortranarray(v[:, start:])
        change = residual[start:]**2 - 1.
    else:
        # Each active eigenvalue s contributes gamma*(1-threshold/(2*s)).
        # All remaining eigenvalues enter only through their sum.
        residual = threshold / active
        value = .5 * lam * (total - active.sum()) + gamma * (count - .5 * residual.sum())
        change = residual**2 - 1.
    grad = ((X @ basis) * change) @ basis.T
    grad += X
    grad *= lam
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


def _chain(W, blocks, products=None):
    values = [W]
    for block in blocks:
        A, B = block[:2]
        wa = W @ A
        if products is not None:
            products.append(wa)
        next_W = wa @ B.T
        if len(block) == 4:
            C, D = block[2:]
            next_W += C @ (D.T @ W)
        values.append(next_W)
        W = next_W
    return values


def _objective(x, loss, lam, gamma, beta, depth, phi, hidden):
    W, blocks = _unpack(x, loss.shape, depth, hidden)
    products = []
    values = _chain(W, blocks, products)
    pred = values[-1]
    value, g = loss(pred)
    last, dlast = _envelope(pred, lam / phi**(depth-1), gamma / phi**(depth-1))
    g += dlast
    value += last + .5 * beta * np.sum(W**2)
    if not blocks:
        return value, (g + beta*W).ravel()
    # Each block of the flat gradient is written once. Block views
    # use the same C-order layout as their corresponding parameters.
    gradient = np.empty_like(x)
    base, grads = _unpack(gradient, loss.shape, depth, hidden)
    for i in reversed(range(len(blocks))):
        P, Q = values[i:i+2]
        a, b = lam / phi**i, gamma / phi**i
        r = P - Q
        value += .5 * a * (r*r).sum() + .5 * b * sum((f*f).sum() for f in blocks[i])
        r *= a
        g -= r
        h = g
        A, B = blocks[i][:2]
        # Differentiate Q = (P A) B' + C (D' P) through both products.
        hb = h @ B
        ga, gb = grads[i][:2]
        np.matmul(P.T, hb, out=ga)
        np.matmul(h.T, products[i], out=gb)
        ga += b*A
        gb += b*B
        g = r
        g += hb @ A.T
        if hidden:
            C, D = blocks[i][2:]
            gc, gd = grads[i][2:]
            np.matmul(h, P.T @ D, out=gc)
            np.matmul(P, h.T @ C, out=gd)
            gc += b*C
            gd += b*D
            g += D @ (C.T @ h)
    np.multiply(W, beta, out=base)
    base += g
    return value, gradient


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
    W = np.asarray(W)
    if (W.shape != (xs[0].shape[1], len(xs)) or W.dtype.kind not in "fiub"
            or not np.isfinite(W).all()):
        raise ValueError("Expected a finite real feature-by-task matrix")
    if regression:
        # Pool observations, including tasks with unequal row counts. Scale
        # before the norm so large finite residuals need no explicit squares.
        count = sum(map(len, ys))
        scale = np.sqrt(count)
        rmse = mae = 0.
        for x, y_task, w in zip(xs, ys, W.T):
            with np.errstate(over="ignore", invalid="ignore"):
                err = x @ w
                err -= y_task
            if not np.isfinite(err).all():
                raise ValueError("Nonfinite residuals. Rescale inputs or coefficients.")
            np.abs(err, out=err)
            err /= scale
            rmse = np.hypot(rmse, norm(err))
            err /= scale
            mae += err.sum()
        return rmse, mae
    with np.errstate(over="ignore", invalid="ignore"):
        scores = [a @ w for a, w in zip(xs, W.T)]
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
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite scores. Rescale inputs or coefficients.")
        errors += np.count_nonzero((values >= 0) != pos)
        rank_sum = (rankdata(values, axis=1) * pos).sum(axis=1)
        auc[idx] = (rank_sum - .5*n*(n+1)) / (n*(size-n))
    return errors / sum(map(len, ys)), np.mean(auc)
