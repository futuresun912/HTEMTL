"""Rank-one progressive HTEMTL with a lifted first-order diagnostic."""
import numpy as np
from scipy.optimize import minimize

from htemtl.model import FactorMap, Model, PreparedTasks


def _scale(s, lam, gamma, beta):
    """Optimal base singular value for positive output singular value s."""
    h = lam*s/(lam + beta)
    g = gamma*s/(lam + beta)
    x = max(h, np.cbrt(g))
    for _ in range(8):
        v = g/x/x
        step = (h - x + v)/(1. + 2.*v/x)
        x += step
        if abs(step) <= 1.e-14*x:
            break
    return x


def _penalty(s, lam, gamma, beta):
    """Depth-two profile for a rank-one output and phi=1."""
    x = _scale(s, lam, gamma, beta)
    residual = min(1., gamma/lam/s/s)
    cost = (.5*beta*x*x + .5*lam*(x-s)**2 + gamma*s/x
            + .5*lam*(s*residual)**2 + gamma*(1.-residual))
    derivative = lam*(s-x) + gamma/x + lam*s*residual**2
    return cost, derivative, x, 1.-residual


def _objective(z, loss, hp):
    """Balanced start, then unconstrained factors. Query only the training loss."""
    d = loss.shape[0]
    a, b = z[:d], z[d:]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    s = na*nb
    if s == 0.:
        # At the cusp return the separate zero candidate as a stopping point.
        return loss(np.zeros(loss.shape))[0], np.zeros_like(z)
    cost, slope, _, _ = _penalty(s, *hp)
    value, grad = loss(a[:, None] * b)
    grad += (slope*(a/na)[:, None])*(b/nb)
    return value + cost, np.concatenate((grad @ b, grad.T @ a))


def _lift(u, v, s, hp, value, steps, converged, hidden):
    if s == 0.:
        x = head = tail = 0.
        u, v = u[:, :0], v[:, :0]
    else:
        _, _, x, tail = _penalty(s, *hp)
        head = s/x
    share = .5 if hidden else 0.
    task = tuple(FactorMap(v*((1.-share)*r), v) for r in (head, tail))
    left = u if hidden else u[:, :0]
    latent = tuple(FactorMap(left*(share*r), left) for r in (head, tail))
    basis = u @ v.T
    return Model(basis*s, task, latent, basis*x, float(value), steps, converged)


def fit_rank_one(problem, start, lam=1.5, gamma=2., beta=.05, *,
                 hidden=True, max_iter=80):
    """Fit a one-direction progressive model using a common initial slope.

    The returned Model uses the usual compact Z and L maps. At rank one
    the two paths have identical profiled objectives. For an unconstrained
    predictor use PreparedTasks.fit(..., depth=2) instead.
    """
    loss = problem.loss
    d, t = loss.shape
    hp = (lam, gamma, beta)
    if (not isinstance(max_iter, (int, np.integer)) or max_iter < 1 or
            not all(np.isfinite(k) and k > 0. for k in hp)):
        raise ValueError("Expected positive penalties and iteration count")
    if np.iscomplexobj(start):
        raise ValueError("Expected a real starting slope")
    a = np.asarray(start, float)
    if a.shape != (d,) or not 0. < np.linalg.norm(a) < np.inf:
        raise ValueError("Expected a finite nonzero common slope of length d")
    scale = np.sqrt(np.linalg.norm(a)/np.sqrt(t))
    z0 = np.concatenate((a/scale, np.full(t, scale)))
    solved = minimize(_objective, z0, args=(loss, hp), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=max_iter, ftol=1.e-12, gtol=1.e-8))
    a, b = solved.x[:d], solved.x[d:]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not np.isfinite(solved.fun):
        raise ArithmeticError("Non-finite optimization result")
    zero = loss(np.zeros((d, t)))[0]
    if zero <= solved.fun or na*nb == 0.:
        return _lift(a[:, None], b[:, None], 0., hp, zero, solved.nit, False, hidden)
    return _lift((a/na)[:, None], (b/nb)[:, None], na*nb, hp,
                 solved.fun, solved.nit, bool(solved.success), hidden)


def first_order(problem, model, lam=1.5, gamma=2., beta=.05, *, hidden=True):
    """Frobenius norm of one subgradient for a nonzero fit_rank_one model.

    Check the *unrestricted* first-layer map and base derivatives. The
    terminal maps have already been minimized exactly. The diagnostic
    requires the same loss, penalties and hidden setting as the fit.
    """
    if (len(model.Z) != 2 or len(model.L) != 2 or
            not all(np.isfinite(k) and k > 0. for k in (lam, gamma, beta))):
        raise ValueError("Expected a depth-two model with positive penalties")
    u, s, vt = np.linalg.svd(model.W, full_matrices=False)
    if not s[0] or np.any(s[1:] > 1.e-10*s[0]):
        raise ValueError("Expected nonzero rank-one output")
    u, v, s = u[:, 0], vt[0], s[0]
    x = _scale(s, lam, gamma, beta)
    # The formulas below assume the particular balanced lift used by this
    # solver. Check its scale and split without building square maps.
    share = .5 if hidden else 0.
    if (not np.allclose(model.W1, x*np.outer(u, v), atol=1.e-10, rtol=1.e-10)
            or not np.allclose(model.Z[0] @ v, ((1.-share)*s/x)*v, atol=1.e-10, rtol=1.e-10)
            or not np.allclose(model.L[0] @ u, (share*s/x)*u, atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Incompatible penalties, model or hidden setting")
    _, g = problem.loss(model.W)
    g += (lam*min(1., gamma/lam/s/s)**2)*model.W + lam*(model.W - model.W1)
    gv, gu = g @ v, g.T @ u
    base = (beta + lam)*model.W1 - lam*model.W
    base += (s/x)*((1.-share)*np.outer(gv, v) + share*np.outer(u, gu))
    task = x*gu + gamma*v
    latent = x*gv + gamma*u if hidden else np.zeros_like(u)
    return float(np.sqrt(np.sum(base**2) + task @ task + latent @ latent))


def weighted_tasks(training, prepared, power=.5):
    """Scale the centered design and labels by the same factor per task."""
    x, y = training
    if not np.isfinite(power) or not 0. <= power <= 1.:
        raise ValueError("Expected a power between zero and one")
    n = np.array(list(map(len, x)))
    if len(n) != len(prepared.ymean) or np.any(n == 0):
        raise ValueError("Expected one nonempty design per school")
    factor = n**float(power)
    factor = np.sqrt(factor/factor.mean())
    tx = [((a-b) @ prepared.projection)*c
          for a, b, c in zip(x, prepared.xmean, factor, strict=True)]
    ty = [(np.asarray(a).reshape(-1)-b)*(c/prepared.sy)
          for a, b, c in zip(y, prepared.ymean, factor, strict=True)]
    return PreparedTasks(tx, ty, regression=True)


def fit_school(x, y, *, power=.5, **options):
    """Return a compact pHTEMTL fit, raw slopes and shrunk intercepts.

    For query rows in task j, use query @ slopes[:, j] + intercepts[j].
    W and W1 in the fitted Model are in reduced, standardized coordinates.
    """
    from experiments.school.school_centered import WithinSchool
    from experiments.school.school_offsets import offset_adjustment

    data = WithinSchool(x, y)
    tasks = data.tasks if power == 0. else data.reweighted(power)
    model = fit_rank_one(tasks, data.pooled(.001)[:, 0], **options)
    slopes, intercepts = data.raw_parameters(model.W)
    return model, slopes, intercepts + offset_adjustment((x, y), data)
