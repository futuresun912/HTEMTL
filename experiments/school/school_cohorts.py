"""Constrained cohort effects for School and shared, training-only tenfold CV."""
import numpy as np

from htemtl.model import _prepare
from experiments.school.school_centered import WithinSchool
from experiments.school.school_consensus import fit_consensus, pooled_shift
from experiments.school.school_consensus_study import GRID


# Infinity gives the unmodified consensus predictions.
PENALTIES = (np.inf, 5., 10., 20., 35., 50., 75., 100., 200.)


def _check(x, y):
    x, y = _prepare(x, y, regression=True)
    if len(x) < 2 or x[0].shape[1] < 3:
        raise ValueError("Expected multiple schools with three cohort indicators")
    z = np.vstack(x)[:, :3]
    if not (((z == 0.) | (z == 1.)).all() and (z.sum(1) == 1.).all()):
        raise ValueError("The first three columns must be one-hot cohort indicators")
    return x, y


def _sums(x, y):
    """Counts, summed features and summed labels per (school, cohort)."""
    zx = np.stack([a[:, :3].T @ a for a in x])
    zy = np.stack([a[:, :3].T @ b for a, b in zip(x, y, strict=True)])
    return np.diagonal(zx, axis1=1, axis2=2), zx, zy


def _adjust(stats, slopes, offsets, penalties):
    """Ridge fit of residuals under a zero empirical mean per school."""
    n, zx, zy = stats
    sums = zy - np.einsum('tcd,dt->tc', zx, slopes) - n*offsets[:, None]
    return _effects(n, sums, penalties)


def _effects(n, sums, penalties):
    """Shared counts across one fit or a batch of different slope fits."""
    # Use a zero multiplier for the disabled setting (infinite penalty).
    # An unobserved cohort has no residuals. Give it an exact zero effect,
    # even for a penalty so small that its reciprocal would overflow.
    inv = 1. / (np.where(n == 0., np.inf, n) + np.asarray(penalties)[:, None, None])
    w = n * inv
    den = (w*n).sum(axis=2, keepdims=True)
    if sums.ndim == 3:
        w, inv, den = w[:, None], inv[:, None], den[:, None]
    mu = (w*sums).sum(axis=-1, keepdims=True) / np.where(den == 0., 1., den)
    return (sums - mu*n) * inv


def fit_school_cohorts(x, y, *, eta, alpha):
    """Fit the consensus model and a centered residual correction.

    The first three columns of each training and query design must be
    one-hot. Return the original reduced Model and adjusted raw slopes and
    offsets. Score with X_new[j] @ slopes[:, j] + offsets[j]. The adjusted
    slopes include extra cohort effects outside the rank-one model.
    """
    from experiments.school.school_consensus import fit_school_consensus

    x, y = _check(x, y)
    if not np.isscalar(alpha) or np.asarray(alpha).dtype.kind not in 'iuf' or not alpha > 0.:
        raise ValueError("Expected positive alpha or infinity to disable the correction")
    model, a, b = fit_school_consensus(x, y, eta=eta)
    if np.isfinite(alpha):
        a[:3] += _adjust(_sums(x, y), a, b, [alpha])[0].T
    return model, a, b


def _folds(x, y):
    """Same contiguous blocks as school.fold, computed once for all folds."""
    sizes = np.array(list(map(len, y)))
    if sizes.min() < 10:
        raise ValueError("Tenfold selection requires at least ten students per school")
    base, rem = divmod(sizes, 10)
    i = np.arange(11)[:, None]
    edges = base*i + np.minimum(i, rem)
    for left, right in zip(edges[:-1], edges[1:]):
        def partition(group):
            inner, held = [], []
            for a, l, r in zip(group, left, right, strict=True):
                inner.append(np.concatenate((a[:l], a[r:])))
                held.append(a[l:r])
            return inner, np.concatenate(held)
        xt, xv = partition(x)
        yt, yv = partition(y)
        task = np.repeat(np.arange(len(y)), right - left)
        yield xt, yt, xv, yv, task


def _score(stats, a, b, error, task, cohort, penalties):
    """Evaluate one or more cohort penalties using the same base predictions."""
    effects = _adjust(stats, a, b, penalties)
    residual = error + effects[:, task, cohort]
    return np.sqrt(np.mean(residual**2, axis=1))


def select_cohorts(train):
    """Select (eta, alpha) on training rows only, returning the RMSE grid.

    As in school.fold, supply already shuffled training data. The grid axes
    are GRID and PENALTIES. Ties use the first row-major entry.
    """
    x, y = _check(*train)
    scores = np.zeros((len(GRID), len(PENALTIES)))
    for xt, yt, xv, yv, task in _folds(x, y):
        data = WithinSchool(xt, yt)
        start = data.pooled(.001)[:, 0]
        problem = data.reweighted(.5)
        shift = pooled_shift(data, start)
        stats = _sums(xt, yt)
        cohort = xv[:, :3].argmax(axis=1)
        for i, eta in enumerate(GRID):
            model = fit_consensus(problem, start, eta=eta)
            a, b = data.raw_parameters(model.W)
            b += shift
            error = np.einsum('nd,nd->n', xv, a.T[task]) + b[task] - yv
            scores[i] += _score(stats, a, b, error, task, cohort, PENALTIES)
    scores /= 10.
    i, j = np.unravel_index(scores.argmin(), scores.shape)
    return (GRID[i], PENALTIES[j]), scores
