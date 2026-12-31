"""Depth-two pHTEMTL step in a fixed pair of singular bases.

Changing singular coefficients alone allows reusing the initial thin SVD.
All candidates are profiled again after clipping and sorting. See SPECTRAL_RAY.md.
"""
import numpy as np

from htemtl.spectral_pair import _assemble, _layer
from htemtl.spectral_step import DirectStep, _check, _values


class SpectralRay:
    """Reuse a nonzero starting predictor for one or more proposed step radii."""

    def __init__(self, problem, start):
        self._path = DirectStep(problem, start)

    def _state(self, lengths, lam, gamma, beta, hidden):
        """Profile without computing another SVD, even after a crossing."""
        order = np.argsort(-lengths, kind="stable")
        s = lengths[order]
        u = self._path._u[:, order]
        v = self._path._vt[order].T
        layer = _layer(s, lam, gamma, beta, hidden)
        residual = (gamma/lam)/np.maximum(s*s, gamma/lam)
        terminal = .5*lam*np.dot(s*residual, s*residual) + gamma*(1.-residual).sum()
        return layer.cost + terminal, (u, s, v, layer, 1.-residual)

    def fit(self, lam, gamma, beta, *, radius, hidden=True):
        """Return a model, decreasing objective history and accepted radius."""
        return next(self.sweep(lam, gamma, beta, [radius], hidden=hidden))

    def sweep(self, lam, gamma, beta, radii, *, hidden=True):
        """Yield independent steps in input order with a shared initial profile.

        First trials use at most eight predictors at once. Rejected trials
        backtrack separately. Keep the supplied problem unchanged throughout.
        """
        from itertools import islice
        _check(lam, gamma, beta, 1., 1.)
        path = self._path
        initial, diag, start = path._initial(lam, gamma, beta, hidden)
        if not np.isfinite(initial):
            raise ValueError("Nonfinite starting objective")
        direction = np.sqrt(path._s/path._norm)*diag
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm):
            raise ValueError("Rescale the starting predictor and penalties")
        if norm > 0.:
            direction = (direction/norm)*path._norm

        def propose(r):
            lengths = np.maximum(path._s - r*direction, 0.)
            if not np.isfinite(lengths).all():
                raise ValueError("Reduce the radius")
            return lengths, (path._u*lengths) @ path._vt

        iterator = iter(radii)
        while chunk := list(islice(iterator, 8)):
            for r in chunk:
                _check(lam, gamma, beta, r, 1.)
            trials = [propose(r) for r in chunk]
            losses = _values(path._loss, [w for _, w in trials])
            for radius, (lengths, w), val in zip(chunk, trials, losses, strict=True):
                accepted = False
                for i in range(16):
                    if norm == 0. or np.array_equal(lengths, path._s):
                        break
                    if val < initial:
                        penalty, state = self._state(lengths, lam, gamma, beta, hidden)
                        value = penalty + val
                        if abs(initial-value) <= 1.e-10*max(1., abs(initial)):
                            value = penalty + path._loss(w)[0]
                        if np.isfinite(value) and value < initial:
                            yield (_assemble(w, state, hidden, value, 1),
                                   [float(initial), float(value)], float(radius))
                            accepted = True
                            break
                    if i < 15:
                        radius *= .5
                        lengths, w = propose(radius)
                        val = path._loss(w)[0]
                if not accepted:
                    yield (_assemble(path._q.copy(), start, hidden, initial, 0),
                           [float(initial)], 0.)
