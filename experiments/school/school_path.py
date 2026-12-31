"""Tenfold School selection using centered fold moments and batched slope fits."""
from dataclasses import dataclass

import numpy as np

from experiments.school.school_cohorts import PENALTIES, _check, _effects, select_cohorts
from experiments.school.school_consensus import _mean_shift
from experiments.school.school_consensus_study import GRID
from experiments.school.school_rank_one import _penalty


def _outside(blocks):
    """Sum all chunks except the held-out one, without subtractive deletion."""
    out = np.empty(blocks.shape, dtype=blocks.dtype)
    out[0] = 0.
    for i in range(1, len(blocks)):
        np.add(out[i-1], blocks[i-1], out=out[i])
    suffix = np.zeros_like(blocks[0])
    for i in range(len(blocks)-2, -1, -1):
        suffix += blocks[i+1]
        out[i] += suffix
    return out


@dataclass
class _Fold:
    n: np.ndarray
    mean: np.ndarray
    scatter: np.ndarray
    task: np.ndarray
    held: np.ndarray


def _moments(x, y):
    """Build each school's centered statistics from its nine training chunks."""
    sizes = np.array(list(map(len, y)))
    if sizes.min() < 10:
        raise ValueError("Tenfold selection requires at least ten students per school")
    whole, left = divmod(sizes[:, None], 10)
    n = whole + (np.arange(10) < left)
    z = np.column_stack((np.vstack(x), np.concatenate(y)))
    ends = n.ravel().cumsum()[:-1]
    means = np.add.reduceat(z, np.r_[0, ends], axis=0) / n.ravel()[:, None]
    centered = z - np.repeat(means, n.ravel(), axis=0)
    chunks = np.split(z, ends)
    blocks = np.stack([a.T @ a for a in np.split(centered, ends)])
    d = z.shape[1]
    inner = _outside(blocks.reshape(len(n), 10, d, d).swapaxes(0, 1))
    means = means.reshape(len(n), 10, d)
    counts = sizes[:, None] - n
    totals = _outside((means*n[..., None]).swapaxes(0, 1))
    for i, within in enumerate(inner):
        # Use only the retained chunks in the between-chunk scatter too.
        mean = totals[i] / counts[:, i, None]
        idx = np.arange(10) != i
        delta = means[:, idx] - mean[:, None]
        scatter = within + delta.swapaxes(1, 2) @ (delta*n[:, idx, None])
        task = np.repeat(np.arange(len(x)), n[:, i])
        yield _Fold(counts[:, i], mean, scatter, task, np.concatenate(chunks[i::10]))


def _path(gram, xy, const, start):
    """Batch the nine independent consensus fits, stopping each separately."""
    t, d, _ = gram.shape
    norm = np.linalg.norm(start)
    if norm == 0.:
        if np.any(xy):
            raise ValueError("A nonzero starting direction is required")
        return np.zeros((len(GRID), d, t))

    def penalty(s):
        return _penalty(s, 1.5, 2., .05)

    initial = (const + .5*start @ gram.sum(0) @ start - start @ xy.sum(1)
               + penalty(norm*np.sqrt(t))[0])
    gram = gram.reshape(t, -1)
    eta = np.asarray(GRID)[:, None]
    u = np.tile(start/norm, (len(eta), 1))
    value = np.full(len(eta), initial)
    active = np.arange(len(eta))
    output = np.zeros((len(eta), d, t))
    rho = np.full(len(eta), penalty(norm*np.sqrt(t))[1] / (norm*np.sqrt(t)))
    for k in range(1, 81):
        q = (u[:, :, None]*u[:, None, :]).reshape(len(u), -1) @ gram.T
        c = u @ xy
        m = q + rho[:, None]
        inv = 1. / (m + eta)
        center = (inv*c).sum(1) / (inv*m).sum(1)
        v = inv * (c + eta * center[:, None])
        h = ((v*v) @ gram).reshape(-1, d, d)
        r = v-v.mean(1, keepdims=True)
        shift = rho*(v*v).sum(1) + eta[:, 0]*(r*r).sum(1)
        h.reshape(len(v), -1)[:, ::d+1] += shift[:, None]
        # A zero loading terminates that path at the zero model.
        h[shift == 0.] = np.eye(d)
        a = np.linalg.solve(h, (v @ xy.T)[..., None])[..., 0]
        scale = np.linalg.norm(a, axis=1)
        u = a / np.where(scale == 0., 1., scale)[:, None]
        v *= scale[:, None]
        s = np.linalg.norm(v, axis=1)
        valid = s > 0.
        safe = np.where(valid, s, 1.)
        cost, derivative = np.array([penalty(sj)[:2] for sj in safe]).T
        new = np.where(valid, const - .5*((u @ xy)*v).sum(1) - .5*rho*s*s + cost, const)
        diff = value - new
        tol = 1.e-14*np.maximum(max(1., const), np.abs(new))
        if not np.isfinite(new).all() or (valid & (diff < -100.*tol)).any():
            raise ArithmeticError("Failed consensus path update")
        done = ~valid | (diff <= tol) | (k == 80)
        take = done & (new < const)
        output[active[take]] = u[take, :, None]*v[take, None, :]
        if done.all():
            break
        active, eta, u = active[~done], eta[~done], u[~done]
        value = new[~done]
        rho = (derivative/safe)[~done]
    return output


def _fit(fold):
    n, mean, scatter = fold.n, fold.mean, fold.scatter
    count = n.sum()
    total = scatter.sum(0)
    centered = mean - (n @ mean)/count
    variance = (total.diagonal() + n @ (centered*centered))/count
    sx = np.sqrt(variance[:-1]).clip(min=.3)
    sy = max(np.sqrt(variance[-1]), np.finfo(float).eps)
    values, vectors = np.linalg.eigh(total[:-1, :-1]/np.outer(sx, sx))
    keep = values > np.finfo(float).eps * max(count, len(sx)) * values[-1]
    if not keep.any():
        raise ValueError("No within-school variation")
    projection = vectors[:, keep] / sx[:, None]
    pooled = values[keep]/count
    rhs = (projection.T @ total[:-1, -1]) / (count*sy)
    start = rhs/(pooled+.001)
    yy = total[-1, -1] / (count*sy*sy)
    rss = yy + start @ (pooled*start - 2.*rhs)
    intercept = mean[:, -1] - mean[:, :-1] @ (sy*(projection @ start))
    shift = _mean_shift(n, intercept, yy, rss, sy)
    weights = np.sqrt(n)
    multipliers = weights/(weights.mean()*n)
    gram = projection.T @ (scatter[:, :-1, :-1] @ projection)
    xy = (projection.T @ scatter[:, :-1, -1].T) * (multipliers/sy)
    const = .5*(multipliers @ scatter[:, -1, -1]) / sy**2
    w = _path(gram*multipliers[:, None, None], xy, const, start)
    slopes = sy*(projection @ w)
    offsets = mean[:, -1]+shift - np.einsum('td,kdt->kt', mean[:, :-1], slopes)
    return slopes, offsets


def _validation(train):
    """Yield school IDs and squared error arrays with axes alpha, eta, pupil."""
    for fold in _moments(*_check(*train)):
        slopes, offsets = _fit(fold)
        n = fold.mean[:, :3] * fold.n[:, None]
        sums = fold.scatter[:, :3] + n[:, :, None] * fold.mean[:, None]
        count = np.rint(n)
        # Shapes (eta, school, cohort) and (alpha, eta, school, cohort).
        resid = (sums[:, :, -1] - np.einsum('tcd,kdt->ktc', sums[:, :, :-1], slopes)
                 - count * offsets[:, :, None])
        effects = _effects(count, resid, PENALTIES)
        task, xv, yv = fold.task, fold.held[:, :-1], fold.held[:, -1]
        cohort = xv[:, :3].argmax(1)
        pred = np.einsum('nd,ndk->nk', xv, slopes.T[task])
        error = pred + offsets.T[task] - yv[:, None]
        error = error.T + effects[:, :, task, cohort]
        yield task, error*error


def select_path(train):
    """Return the same (eta, alpha) and 9-by-9 grid as select_cohorts.

    Supply within-school shuffled training rows, with the three one-hot
    cohort indicators first. The final refit still uses fit_school_cohorts.
    """
    scores = np.zeros((len(GRID), len(PENALTIES)))
    for _, squared in _validation(train):
        scores += np.sqrt(squared.mean(axis=2)).T
    scores /= 10
    return _select(train, scores)


def _select(train, scores):
    best = np.partition(scores.ravel(), 1)[:2]
    if best[1]-best[0] <= 1.e-8*max(1., best[0]):
        # Retain the reference decision rule when roundoff could change a tie.
        return select_cohorts(train)
    i, j = np.unravel_index(scores.argmin(), scores.shape)
    return (GRID[i], PENALTIES[j]), scores
