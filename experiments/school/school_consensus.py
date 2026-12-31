"""Alternating quadratic majorization for rank-one progressive regression."""
import numpy as np

from experiments.school.school_rank_one import _lift, _penalty
from experiments.school.school_centered import WithinSchool


def _loadings(q, c, rho, eta):
    """Solve [diag(q + rho) + eta (I - 11'/T)] v = c in linear time."""
    inv = 1. / (q + rho + eta)
    # Rewriting T - eta * sum(inv) avoids subtracting nearly equal terms.
    center = (inv @ c) / (inv @ (q + rho))
    return inv * (c + eta * center)


def fit_consensus(problem, start, lam=1.5, gamma=2., beta=.05, *,
                  eta=0., hidden=True, max_iter=80):
    """Fit a rank-one model from a PreparedTasks regression problem.

    eta=0 keeps the original rank-one objective. eta>0 adds half eta
    times the sum of squared distances to the mean output slope.
    start is a shared direction in the input coordinates of problem.
    The solver compares against zero and returns compact maps.
    """
    loss = problem.loss
    gram = getattr(loss, 'gram', None) if loss.regression else None
    if gram is None or gram.ndim != 3:
        raise ValueError("Expected separate regression tasks")
    hp = (lam, gamma, beta)
    if (not all(np.isfinite(v) and v > 0. for v in hp)
            or not np.isfinite(eta) or eta < 0.
            or not isinstance(max_iter, (int, np.integer)) or max_iter < 1):
        raise ValueError("Expected positive penalties and iteration count, eta >= 0")
    d, t = loss.shape
    if np.iscomplexobj(start):
        raise ValueError("Expected a real starting slope")
    u = np.asarray(start, float)
    s = np.linalg.norm(u)
    if u.shape != (d,) or not np.isfinite(s):
        raise ValueError("Expected a finite common slope of length d")
    if s == 0. and np.any(loss.xy):
        raise ValueError("A nonzero starting direction is required")

    def zero(k):
        return _lift(np.empty((d, 0)), np.empty((t, 0)), 0., hp, loss.const,
                     k, False, hidden)

    if s == 0.:
        return zero(0)
    u = u / s
    v = np.full(t, s)
    gram = gram.reshape(t, -1)
    value = loss(np.outer(u, v))[0] + _penalty(s*np.sqrt(t), *hp)[0]
    done = False
    for k in range(1, max_iter + 1):
        s = np.linalg.norm(v)
        rho = _penalty(s, *hp)[1] / s

        # One sweep of block minimizations of the same quadratic majorizer.
        q = gram @ np.outer(u, u).ravel()
        v = _loadings(q, u @ loss.xy, rho, eta)
        if not np.any(v):
            return zero(k)
        h = ((v*v) @ gram).reshape(d, d)
        r = v - v.mean()
        h.flat[::d+1] += rho * (v @ v) + eta * (r @ r)
        a = np.linalg.solve(h, loss.xy @ v)
        scale = np.linalg.norm(a)
        if scale == 0.:
            return zero(k)
        u = a / scale
        v *= scale

        # At the new a, the quadratic value minus its constant is
        # -a' C v_old / 2. Replace the surrogate penalty by the exact one.
        s = np.linalg.norm(v)
        new = (loss.const - .5 * (u @ loss.xy @ v)
               - .5 * rho * s*s + _penalty(s, *hp)[0])
        if not np.isfinite(new):
            raise ArithmeticError("Nonfinite rank-one objective")
        diff = value - new
        value = new
        tol = 1.e-14 * max(1., abs(value), loss.const)
        if diff < -100.*tol:
            raise ArithmeticError("Rank-one majorization failed to decrease")
        if diff <= tol:
            done = True
            break
    if value >= loss.const:
        return zero(k)
    return _lift(u[:, None], (v/s)[:, None], s, hp, value, k, done, hidden)


def pooled_shift(data, start):
    """Reproduce the School residual-mean correction using cached statistics."""
    n = data.sizes
    if len(n) < 2 or n.sum() <= len(n):
        raise ValueError("Expected multiple schools and within-school replication")
    means = data.ymean - data.xmean @ (data.sy * (data.projection @ start))
    yy = (n @ data.tasks.loss.yy) / n.sum()
    rss = yy + start @ (data.gram @ start - 2. * data.xy)
    return _mean_shift(n, means, yy, rss, data.sy)


def _mean_shift(n, means, yy, rss, sy):
    if rss <= np.finfo(float).eps * 16. * yy:
        return np.zeros_like(means)
    noise = sy**2 * rss * n.sum() / (n.sum() - len(n))
    sampling = noise / n
    denom = max(0., means.var(ddof=1) - sampling.mean()) + sampling
    center = np.average(means, weights=1. / denom)
    return (center - means) * sampling / denom


def fit_school_consensus(x, y, *, power=.5, eta=1., **options):
    """Return a reduced model, original slopes and corrected intercepts.

    Predict school j with x_new @ slopes[:, j] + intercepts[j]. The
    default enables partial pooling. Set eta=0 to match the objective
    used by school_rank_one.fit_school with the same power and penalties.
    """
    data = WithinSchool(x, y)
    start = data.pooled(.001)[:, 0]
    model = fit_consensus(data.reweighted(power), start, eta=eta, **options)
    slopes, offsets = data.raw_parameters(model.W)
    return model, slopes, offsets + pooled_shift(data, start)
