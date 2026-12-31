"""Two-sided transfer between predictors for depth-two nuclear-norm HTEMTL."""
from dataclasses import dataclass

import numpy as np
from scipy.special import erfcx, ndtr

from experiments.synthetic.anchored import membership
from htemtl.model import FactorMap, Model, PreparedTasks, _envelope, _terminal
from experiments.synthetic.refine import stabilize
from experiments.synthetic.subspace import cosine
from experiments.synthetic.transport import nuclear, transport


@dataclass(frozen=True)
class Lift:
    """A feasible pair of maps, its sum of nuclear norms and a lower bound."""
    z: np.ndarray
    left: FactorMap
    cost: float
    bound: float
    iterations: int


def _norm(a):
    return np.linalg.norm(a, 'nuc')


def _soft(a, threshold):
    u, s, v = np.linalg.svd(a, full_matrices=False)
    return (u * np.maximum(s - threshold, 0.)) @ v


def _predictor(x):
    if np.iscomplexobj(x):
        raise ValueError("Expected a real predictor")
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite feature-by-task predictor")
    return a


def _polar_start(a, r, s, tau):
    """Pure-left transfer plus a normal displacement and a dual bound.

    D=[A S^-1; R] gives a feasible primal with B=0. Its polar factor
    is a nuclear subgradient, including for rank-deficient D. The
    other component of a constraint normal is then determined by S.
    """
    d = np.vstack((a/s, r))
    u, values, vt = np.linalg.svd(d, full_matrices=False)
    polar = u @ vt
    right = s[:, None]*polar[:len(s)]/s
    scale = max(1., np.linalg.norm(right, 2))
    cost = float(values.sum())
    return d, cost, cost/scale, tau*right, d+tau*polar


def lift(base, target, *, hidden=True, iterations=24, accelerated=False):
    """Reduce the nuclear cost while maintaining P Z + L P = Q.

    Requires a full-column-rank P. With hidden=False, return the unique
    least-squares Z, allowing only the projection of Q onto the span of P.
    iterations=0 returns the simple residual lift. The bound concerns only
    this fixed-P conditional map problem. With accelerated=True and a
    positive budget, seed the dual from a polar decomposition, over-relax
    the projection residual and check costs every eight steps and at
    termination. See BILATERAL.md and POLAR.md.
    """
    p, q = _predictor(base), _predictor(target)
    if (q.shape != p.shape or not isinstance(iterations, (int, np.integer))
            or iterations < 0):
        raise ValueError("Check predictor shapes and iteration count")
    u, s, vt = np.linalg.svd(p, full_matrices=False)
    if len(s) < p.shape[1] or s[-1] <= 1.e-9*s[0]:
        raise ValueError("Expected a well-conditioned full-column-rank base")
    j = q @ vt.T
    a = u.T @ j
    b = a/s[:, None]
    if not hidden:
        cost = _norm(b)
        return Lift(vt.T @ b @ vt, FactorMap(u[:, :0], u[:, :0]), cost, cost, 0)
    v, r = np.linalg.qr((j-u @ a)/s)
    k = len(s)
    d = np.vstack((np.zeros_like(b), r))
    best, lower = _norm(b)+_norm(d), 0.
    best_b, best_d = b, d
    # Douglas-Rachford splitting between the nuclear and affine terms.
    # The projection step is feasible after every iteration.
    x, y = b, d
    denom = np.add.outer(s*s, s*s)
    tau = best/(2*k)
    done = 0
    fast = accelerated and iterations > 0 and best > 0.
    if fast:
        tau *= 4.
        pure, cost, lower, x, y = _polar_start(a, r, s, tau)
        if cost < best:
            best_b, best_d, best = np.zeros_like(b), pure, cost
        if best-lower <= 1.e-9*best:
            iterations = 0
    for i in range(1, iterations + 1):
        if best == 0.:
            break
        bh, dh = _soft(x, tau), _soft(y, tau)
        b, d = 2*bh-x, 2*dh-y
        correction = (a - s[:, None]*b - d[:k]*s)/denom
        b += s[:, None]*correction
        d[:k] += correction*s
        d[k:] = r
        if not fast or i % 8 == 0 or i == iterations:
            if fast:
                # Keep low-rank B from the proximal step and enforce
                # feasibility through X before evaluating the cost.
                feasible = np.vstack(((a-s[:, None]*bh)/s, r))
                cost = _norm(bh)+_norm(feasible)
                if cost < best:
                    best_b, best_d, best = bh, feasible, cost
            else:
                cost = _norm(b) + _norm(d)
                if cost < best:
                    best_b, best_d, best = b, d, cost
            # Project dual subgradients to the constraint normal space,
            # then radially rescale until both spectral norms are at most one.
            ydual = y-dh
            h = (s[:, None]*(x-bh) + ydual[:k]*s)/denom
            ydual[:k] = h*s
            scale = max(np.linalg.norm(s[:, None]*h, 2), np.linalg.norm(ydual, 2))
            if scale > 0:
                lower = max(lower, (np.sum(h*a)+np.sum(ydual[k:]*r))/scale)
        if fast:
            x, y = x+1.6*(b-bh), y+1.6*(d-dh)
        else:
            x, y = x+(b-bh), y+(d-dh)
        done += 1
        if best-lower <= 1.e-9*best:
            break
    left = FactorMap(u @ best_d[:k]+v @ r, u)
    return Lift(vt.T @ best_b @ vt, left, best, float(lower), done)


def _posterior(x, y, cov, steps, sigma=.175, *, refresh=False):
    """Mixed precision version of refine.posterior on normalized inputs."""
    return _messages(x, y, cov, steps, sigma, refresh=refresh)[0]


def _messages(x, y, cov, steps, sigma, *, refresh=False, state=None,
              delay=4, floor=.03, relaxation=1.):
    """Return all three variables needed to resume the Gaussian iteration."""
    tasks, _, d = x.shape
    w = np.zeros((d, tasks))
    residual = np.zeros_like(y, dtype=float)
    variance = np.diag(cov)
    if state is not None:
        w, residual, variance = state
    allowed = np.abs(cov) > .01
    precision = np.linalg.inv(cov)
    for i in range(steps):
        projected = (x @ w.T.astype('f')[..., None])[..., 0]
        cavity = projected - variance[:, None]*residual
        sd = np.sqrt(variance[:, None] + sigma**2)
        z = y*cavity/sd
        # For very negative margins use the scaled complementary error
        # function, avoiding a 0/0 Mills ratio.
        tails = z < -10.
        mills = np.empty_like(z)
        mills[tails] = np.sqrt(2/np.pi)/erfcx(-z[tails]/np.sqrt(2.))
        middle = z[~tails]
        mills[~tails] = np.exp(-.5*middle**2)/(np.sqrt(2*np.pi)*ndtr(middle))
        residual = y*mills/sd
        curvature = (mills*(z+mills) / sd**2).sum(axis=1)/d
        field = (x.transpose(0, 2, 1) @ residual.astype('f')[..., None])[..., 0].T
        cc = np.linalg.inv(precision + np.diag(curvature))
        w = (field+w*curvature) @ cc
        variance = np.diag(cc)
        if i >= delay and (refresh or i % 3 == 1) and i+1 < steps:
            moment = stabilize(w.T @ w/d+cc, floor=floor)
            if relaxation != 1.:
                moment = relaxation*moment + (1.-relaxation)*cov
            cov = stabilize(moment*allowed, floor=floor)
            precision = np.linalg.inv(cov)
    return w, residual, variance


def _inputs(training, scale, mix, sigma):
    x, y = training
    if (np.iscomplexobj(x) or np.iscomplexobj(y) or np.ndim(x) != 3
            or np.shape(y) != np.shape(x)[:2] or not np.isin(y, [-1, 1]).all()
            or not np.isfinite([scale, mix, sigma]).all() or sigma <= 0
            or not 0 <= mix <= 1 or scale <= 0):
        raise ValueError("Check balanced training arrays, signs and settings")
    p = PreparedTasks(x, y)
    if p.loss.shape[0] < p.loss.shape[1]:
        raise ValueError('The map proposal needs at least as many features as tasks')
    x = np.asarray(x, dtype='f')/np.float32(np.sqrt(p.loss.shape[0]))
    if not np.isfinite(x).all():
        raise ValueError('Rescale inputs for the mixed precision proposal')
    y = np.asarray(y, dtype=float)
    return p, x, y


def prepare(training, *, scale=1.6, mix=.8, sigma=.15, refresh=False):
    """Propose a transfer on the balanced Gaussian Section 6.2 design.

    With refresh=True update the coupled covariance after each step
    from the fifth, using the original support and eigenvalue floor.
    The independent base is identical in both modes.
    """
    p, x, y = _inputs(training, scale, mix, sigma)
    w = _posterior(x, y, np.eye(len(x)), 9)
    c = cosine(w)
    mask = np.mean([membership(c, t) for t in (-1., 0., 1.)], axis=0)
    cov = scale*c*mask
    np.fill_diagonal(cov, 1.)
    alt = _posterior(x, y, stabilize(cov), 12, sigma, refresh=refresh)
    return p, .35*w, .5625*(alt+mix*(transport(alt, mask)-alt))


def fit(problem, base, target, lam=5.e-5, gamma=.0014, beta=.00015,
        *, hidden=True, iterations=24, steps=1, rate=.1, accelerated=False):
    """Try a map transfer, then update all base weights with maps fixed.

    Returns a Model, accepted objective values (first value is the
    identity start), the attempted lift and its accepted fraction.
    accelerated controls only the conditional map solver. See lift().
    """
    p, q = _predictor(base), _predictor(target)
    if (p.shape != problem.loss.shape or not isinstance(steps, (int, np.integer))
            or steps < 0 or not np.isfinite([lam, gamma, beta, rate]).all()
            or min(lam, gamma, beta, rate) <= 0.):
        raise ValueError("Check predictor dimensions, penalties and step controls")
    proposal = lift(p, q, hidden=hidden, iterations=iterations, accelerated=accelerated)
    return _finish(problem, p, proposal, lam, gamma, beta, hidden, steps, rate)


def _finish(problem, p, proposal, lam, gamma, beta, hidden, steps, rate):
    """Backtrack a feasible map proposal and make unrestricted base updates."""
    eye = np.eye(p.shape[1])
    lnorm = nuclear(proposal.left)

    def evaluate(w, z, l, reg):
        out = w @ z + l @ w
        data, grad = problem.loss(out)
        end, extra = _envelope(out, lam, gamma)
        diff = w - out
        value = data+end+.5*lam*np.sum(diff**2)+.5*beta*np.sum(w**2)+gamma*reg
        h = grad+extra-lam*diff
        g = h @ z.T+l.right @ (l.left.T @ h)+beta*w+lam*diff
        return float(value), g, out

    z, l = eye, FactorMap(p[:, :0], p[:, :0])
    reg = len(eye)
    value, grad, out = evaluate(p, z, l, reg)
    if not np.isfinite(value):
        raise ValueError("Rescale the initial predictor or data")
    trace = [value]
    fraction = 0.
    for i in range(15):
        a = .5**i
        zt = eye+a*(proposal.z-eye)
        lt = FactorMap(a*proposal.left.left, proposal.left.right)
        rt = _norm(zt)+a*lnorm
        cand = evaluate(p, zt, lt, rt)
        if cand[0] < value:
            value, grad, out = cand
            z, l, reg, fraction = zt, lt, rt, a
            trace.append(value)
            break
    for _ in range(steps):
        for i in range(16):
            wt = p-(rate*.5**i)*grad
            cand = evaluate(wt, z, l, reg)
            if cand[0] < value:
                value, grad, out = cand
                p = wt
                trace.append(value)
                break
        else:
            break
    z2, l2 = _terminal(out, lam, gamma, hidden, compact=True)
    model = Model(out, (z, z2), (l, l2), p, value, len(trace)-1, False)
    return model, trace, proposal, fraction
