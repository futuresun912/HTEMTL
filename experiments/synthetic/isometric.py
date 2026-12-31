"""Closed-form transfer from a calibrated frame in the initial task span."""

import numpy as np

from experiments.synthetic.anchored import membership
from experiments.synthetic.bilateral import Lift, _finish, _inputs, _messages, _predictor
from htemtl.model import FactorMap
from experiments.synthetic.refine import stabilize
from experiments.synthetic.subspace import cosine
from experiments.synthetic.transport import transport


def prepare(training):
    """Warm-start the coupled Gaussian proposal on signed balanced tasks.

    Use only on isotropic designs like Section 6.2. Training contains
    the (task, sample, feature) input and (task, sample) signed labels.
    """
    return _prepare(training, 12, .01, 1.5)


def _prepare(training, steps, floor, relaxation):
    scale, mix, sigma = 1.6, .8, .15
    problem, x, y = _inputs(training, scale, mix, sigma)
    state = _messages(x, y, np.eye(len(x)), 4, .175)
    w = state[0]
    corr = cosine(w)
    mask = np.mean([membership(corr, t) for t in (-1., 0., 1.)], axis=0)
    cov = scale*corr*mask
    np.fill_diagonal(cov, 1.)
    alt, _, _ = _messages(x, y, stabilize(cov), steps, sigma, state=state,
                          delay=1, refresh=True, floor=floor, relaxation=relaxation)
    target = .5625*(alt+mix*(transport(alt, mask)-alt))
    return problem, .35*w, target


def frame(base, target, lam=5.e-5, gamma=.0014, beta=.00015, *, hidden=True):
    """Optimize a scaled orthonormal base in span(base) for a fixed target.

    With hidden=False use the same frame, and fit the projection of the
    target instead. Return the new base and its conditional map proposal.
    """
    p, q = _predictor(base), _predictor(target)
    if (q.shape != p.shape or not np.isfinite([lam, gamma, beta]).all()
            or min(lam, gamma, beta) <= 0.):
        raise ValueError("Check predictor shapes and positive penalties")
    u, s, _ = np.linalg.svd(p, full_matrices=False)
    k = p.shape[1]
    if len(s) != k or s[-1] <= 1.e-9*s[0]:
        raise ValueError("Expected a well-conditioned full-column-rank base")
    v, projected, vt = np.linalg.svd(u.T @ q, full_matrices=False)
    unit = (u @ v) @ vt
    nuclear = np.linalg.norm(q, "nuc")
    if not nuclear > 0:
        raise ValueError("Expected a nonzero target")
    # Minimize a*c^2/2 - b*c + d/c. Newton from b/a + (d/a)^(1/3)
    # remains positive and moves below the root on the first step.
    # Evaluate via a ratio to avoid cubing a large scale.
    a = (lam + beta)*k
    shift = lam*projected.sum()/a
    root = np.cbrt(gamma*nuclear/a)
    c = shift + root
    if not np.isfinite(c) or root <= 0.:
        raise ValueError("Rescale target and penalties")
    for _ in range(8):
        ratio = root/c
        c -= (c - shift - root*ratio**2)/(1. + 2.*ratio**3)
    if hidden:
        z = np.zeros((k, k))
        left = FactorMap(q/c, unit)
        cost = nuclear/c
    else:
        z = (unit.T @ q)/c
        left = FactorMap(p[:, :0], p[:, :0])
        cost = projected.sum()/c
    return c*unit, Lift(z, left, float(cost), float(cost), 0)


def fit(problem, base, target, lam=5.e-5, gamma=.0014, beta=.00015, *,
        hidden=True, steps=1, rate=.1):
    """Use the calibrated frame, then the usual map and base line searches.

    The returned trace starts from the new base with identity task map.
    The fitted base is free to leave that frame. The certificate refers
    only to the conditional map proposal before line search.
    """
    if (np.shape(base) != problem.loss.shape or not isinstance(steps, (int, np.integer))
            or steps < 0 or not np.isfinite(rate) or rate <= 0.):
        raise ValueError("Check base dimensions, step count and rate")
    p, proposal = frame(base, target, lam, gamma, beta, hidden=hidden)
    return _finish(problem, p, proposal, lam, gamma, beta, hidden, steps, rate)
