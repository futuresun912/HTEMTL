"""One profiled pHTEMTL update from a strong output predictor.

Cache the loss, gradient and thin SVD at a common starting matrix.
Only the optimization metric changes. All trials must decrease the
same depth-two profiled objective as spectral_pair.fit.
"""
from itertools import islice

import numpy as np

from htemtl.model import _Loss, _logistic

from htemtl.spectral_pair import _assemble, _layer, _profile


def _check(lam, gamma, beta, radius, damping):
    hp = (lam, gamma, beta, radius, damping)
    if (not all(np.isscalar(t) and np.asarray(t).dtype.kind in "iuf" and np.isfinite(t)
                and t > 0 for t in hp) or damping > 1):
        raise ValueError("Need positive finite penalties, radius and damping <= 1")


def _values(loss, candidates):
    """Forward pass only for binary PreparedTasks. Generic fallback for other losses."""
    if type(loss) is not _Loss or loss.regression:
        return [loss(w)[0] for w in candidates]
    # Keep tasks together, with one contiguous candidate axis per input row.
    columns = np.stack([w.T for w in candidates], axis=-1)
    out = np.zeros(len(candidates))
    for idx, a, n in loss.batches:
        signed = a @ columns[idx]
        out += _logistic(signed, axis=(0, 1), gradient=False) / n
    return out


class DirectStep:
    """Reusable depth-two start. Keep the supplied problem unchanged."""

    def __init__(self, problem, start):
        if np.iscomplexobj(start):
            raise ValueError("Expected a real starting predictor")
        self._q = q = np.array(start, dtype=float, copy=True)
        if q.shape != problem.loss.shape or not np.isfinite(q).all():
            raise ValueError("Expected finite starting weights aligned with the problem")
        self._u, self._s, self._vt = np.linalg.svd(q, full_matrices=False)
        self._norm = np.linalg.norm(self._s)
        if not np.isfinite(self._norm) or self._norm == 0:
            raise ValueError("Need a nonzero predictor with a finite Frobenius norm")
        self._loss = problem.loss
        self._value, grad = self._loss(q)
        if not np.isfinite(self._value) or not np.isfinite(grad).all():
            raise ValueError("Check the initial loss and gradient")
        self._diag = np.einsum("ij,ij->i", self._u.T @ grad, self._vt)
        self._off = grad - (self._u * self._diag) @ self._vt

    def _initial(self, lam, gamma, beta, hidden):
        """Initial profile, including the optimized terminal map at phi=1."""
        s = self._s
        layer = _layer(s, lam, gamma, beta, hidden)
        residual = (gamma/lam) / np.maximum(s*s, gamma/lam)
        value = (self._value + layer.cost + .5*lam*np.dot(s*residual, s*residual)
                 + gamma*(1.-residual).sum())
        diag = self._diag + layer.grad + lam*s*residual**2
        state = (self._u, s, self._vt.T, layer, 1.-residual)
        return value, diag, state

    def _trial(self, diag, radius, damping, safeguard):
        norm = np.hypot(np.linalg.norm(diag), damping*np.linalg.norm(self._off))
        if not np.isfinite(norm):
            raise ValueError("Rescale the penalties or starting predictor")
        if norm == 0:
            return self._q
        step = radius*self._norm/norm
        delta = step*diag
        if safeguard:
            delta = np.minimum(self._s, delta)
        w = self._q - (self._u*delta) @ self._vt - (step*damping)*self._off
        if not np.isfinite(w).all():
            raise ValueError("Rescale the step radius")
        return w

    def _search(self, hp, hidden, initial, w, loss, radius, damping, safeguard):
        value, diag, state = initial
        if not np.isfinite(value):
            raise ValueError("Nonfinite initial objective")
        for j in range(16):
            if w is self._q:
                break
            if j:
                radius *= .5
                w = self._trial(diag, radius, damping, safeguard)
                loss = self._loss(w)[0]
            if loss >= value:
                continue
            reg, _, candidate = _profile(w, *hp, 2, hidden, 1.)
            end = loss + reg
            if abs(value-end) <= 1.e-10*max(1., abs(value)):
                # Avoid changing the acceptance decision via reduction order.
                end = self._loss(w)[0] + reg
            if np.isfinite(end) and end < value:
                model = _assemble(w, candidate, hidden, end, 1)
                return model, [float(value), float(end)], radius
        return _assemble(self._q.copy(), state, hidden, value, 0), [float(value)], 0.

    def fit(self, lam, gamma, beta, *, radius, damping, hidden=True, safeguard=True):
        """Fit one update and return (model, trace, accepted_relative_radius).

        Radius measures the proposed step norm relative to the starting
        predictor before the optional safeguard. Damping scales the gradient
        orthogonal to changes of singular values. At damping=1 without the
        safeguard this is a normalized Euclidean gradient step.
        """
        hp = lam, gamma, beta
        _check(*hp, radius, damping)
        initial = self._initial(*hp, hidden)
        w = self._trial(initial[1], radius, damping, safeguard)
        return self._search(hp, hidden, initial, w, self._loss(w)[0],
                            radius, damping, safeguard)

    def sweep(self, grid, *, hidden=True, safeguard=True, batch_size=12):
        """Yield fit results in order of (lam, gamma, beta, radius, damping) tuples.

        Cache the initial profile per penalty triple within a batch. Binary
        per-task losses evaluate the first trial of each candidate together.
        Backtracking proceeds independently whenever a first trial fails.
        """
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("Expected a positive batch size")
        remaining = iter(grid)
        while chunk := list(islice(remaining, int(batch_size))):
            cache, candidates = {}, []
            for lam, gamma, beta, radius, damping in chunk:
                hp = lam, gamma, beta
                _check(*hp, radius, damping)
                if hp not in cache:
                    cache[hp] = self._initial(*hp, hidden)
                candidates.append(self._trial(cache[hp][1], radius, damping, safeguard))
            losses = _values(self._loss, candidates)
            for key, w, value in zip(chunk, candidates, losses, strict=True):
                hp = tuple(key[:3])
                yield self._search(hp, hidden, cache[hp], w, value, *key[3:], safeguard)
