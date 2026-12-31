"""Depth-two HTEMTL using a spectral parameterization of the first layer.

At fixed output Q this is exact for the model with L=0. With hidden
maps it compares that solution to feasible rank-one representations of
pairs of singular directions. See SPECTRAL_PAIR.md for scope and proof.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from htemtl.model import FactorMap, Model


def _block(a, b, lam, gamma, beta):
    """Optimal base scale and first-layer cost for a >= b >= 0."""
    h = lam/(lam + beta) * (a-b)
    g = gamma/(lam + beta) * (a+b)
    # Positive root of x - h - g/x**2. The maximum starts below
    # the root. Newton steps increase monotonically by concavity.
    x = np.maximum(h, np.cbrt(g))
    for _ in range(7):
        den = np.where(x > 0, x, 1.)
        v = (g/den)/den
        x = x + (h - x + v)/(1. + 2.*v/den)
    # x=0 occurs only for the zero block.
    inverse = 1./np.where(x > 0, x, 1.)
    value = (.5*beta*x*x + .5*lam*((x-a)**2 + b*b + 2*x*b)
             + gamma*(a+b)*inverse)
    return x, value


@dataclass
class _Layer:
    cost: float
    grad: np.ndarray
    scales: np.ndarray
    first: np.ndarray
    second: np.ndarray

    def maps(self, u, s, v):
        """Lift disjoint blocks back into the original coordinate systems."""
        i, j = self.first, self.second
        single = s > 0
        single[i] = single[j] = False
        x = self.scales[single]
        base = (u[:, single]*x) @ v[:, single].T
        zl = v[:, single] * (s[single]/x)
        zr = v[:, single]
        left = right = u[:, :0]
        if len(i):
            mass = s[i] + s[j]
            p, q = np.sqrt(s[i]/mass), np.sqrt(s[j]/mass)
            up, um = u[:, i]*p + u[:, j]*q, u[:, i]*p - u[:, j]*q
            vp, vm = v[:, i]*p + v[:, j]*q, v[:, i]*p - v[:, j]*q
            x = self.scales[i]
            base += (up*x) @ vm.T
            weight = .5*mass/x
            zl = np.column_stack((zl, vm*weight))
            zr = np.column_stack((zr, vp))
            left, right = um*weight, up
        return base, FactorMap(zl, zr), FactorMap(left, right)


def _layer(s, lam, gamma, beta, hidden, half_rank=False):
    """Singular values are in non-increasing order. Match across halves."""
    x, cost = _block(s, 0., lam, gamma, beta)
    grad = lam*(s-x) + gamma/np.where(x > 0, x, 1.)
    grad[s == 0] = 0.
    k = (len(s)+1)//2
    if hidden and k < len(s):
        pair_x, pair_cost = _block(s[:k, None], s[None, k:], lam, gamma, beta)
        savings = cost[:k, None] + cost[None, k:] - pair_cost
        savings[:, s[k:] == 0] = 0.
        if half_rank:
            # Use a full matching to guarantee rank(W1) <= ceil(min(d,T)/2).
            # A zero second singular value already needs only one base mode.
            rows, cols = linear_sum_assignment(-savings)
            keep = s[k+cols] > 0.
        else:
            rows, cols = linear_sum_assignment(-np.maximum(savings, 0.))
            keep = savings[rows, cols] > 0.
        i, c = rows[keep], cols[keep]
        j = k + c
        h = pair_x[i, c]
        x[i], x[j] = h, 0.
        cost[i], cost[j] = pair_cost[i, c], 0.
        grad[i] = lam*(s[i]-h) + gamma/h
        grad[j] = lam*(s[j]+h) + gamma/h
    else:
        i = j = np.empty(0, dtype=int)
    return _Layer(float(cost.sum()), grad, x, i, j)


def _profile(q, lam, gamma, beta, depth, hidden, phi, half_rank=False):
    """Profile regularization and retain enough information to form maps."""
    u, s, vt = np.linalg.svd(q, full_matrices=False)
    if half_rank and not hidden:
        k = (len(s)+1)//2
        s[k:] = 0.
    layer = None
    if depth == 2:
        layer = _layer(s, lam, gamma, beta, hidden, half_rank)
        value, grad = layer.cost, layer.grad
        lam, gamma = lam/phi, gamma/phi
    else:
        value, grad = .5*beta*np.dot(s, s), beta*s
    residual = (gamma/lam)/np.maximum(s*s, gamma/lam)
    value += .5*lam*np.dot(s*residual, s*residual) + gamma*(1.-residual).sum()
    grad = grad + lam*s*residual**2
    return value, (u * grad) @ vt, (u, s, vt.T, layer, 1.-residual)


def _assemble(q, state, hidden, value, steps):
    u, s, v, layer, retention = state
    active = retention > 0
    z = v[:, active]
    w = retention[active]/(2. if hidden else 1.)
    zs = (FactorMap(z*w, z),)
    ls = ((FactorMap(u[:, active]*w, u[:, active]) if hidden
           else FactorMap(u[:, :0], u[:, :0])),)
    if layer is not None:
        base, z1, l1 = layer.maps(u, s, v)
        zs, ls = (z1,) + zs, (l1,) + ls
    else:
        base = q
    return Model(q, zs, ls, base, float(value), steps, False)


def fit(problem, start, lam, gamma, beta, *, hidden=True, depth=2, phi=1.,
        steps=1, rate=1., half_rank=False):
    """Fit from a supplied output predictor and a PreparedTasks object.

    steps=0 returns a factorization at the supplied output. Positive steps
    update the output with backtracking and re-fit the maps on each trial.
    Gradients apply on smooth branches of the profile. At ties the chosen
    SVD and assignment give a trial direction only. No convergence claim.

    The optional half_rank stress test at depth two caps the rank of W1
    at ceil(min(d,T)/2). With hidden=False this projects the initial and
    each proposed output to this rank, including when steps=0.
    """
    if np.iscomplexobj(start):
        raise ValueError("Expected a real predictor")
    q = np.array(start, dtype=float, copy=True)
    if q.shape != problem.loss.shape or not np.isfinite(q).all():
        raise ValueError("Expected a finite feature-by-task starting predictor")
    if (not isinstance(steps, (int, np.integer)) or steps < 0 or depth not in (1, 2)
            or not all(np.isfinite(t) and t > 0 for t in (lam, gamma, beta, phi, rate))):
        raise ValueError("Check penalties, depth, step and update count")

    if half_rank and depth != 2:
        raise ValueError("The half-rank experiment requires depth two")

    def evaluate(w):
        reg, extra, state = _profile(w, lam, gamma, beta, depth, hidden, phi, half_rank)
        if half_rank and not hidden:
            u, s, v = state[:3]
            w = (u*s) @ v.T
        loss, derivative = problem.loss(w)
        return loss + reg, derivative + extra, state, w

    value, grad, state, q = evaluate(q)
    if not np.isfinite(value):
        raise ValueError("Rescale the initial predictor or inputs")
    trace = [float(value)]
    for _ in range(steps):
        lr = rate
        for _ in range(16):
            candidate = q - lr*grad
            result = evaluate(candidate)
            if np.isfinite(result[0]) and result[0] < value:
                value, grad, state, q = result
                trace.append(float(value))
                break
            lr *= .5
        else:
            break
    return _assemble(q, state, hidden, value, len(trace)-1), trace
