"""Fit the fixed mixed-gradient pipeline without validation or test images."""
from dataclasses import dataclass

import numpy as np

from experiments.images.fashion_features import _projection
from experiments.images.fashion_kernel import SELECTED, multiscale
from experiments.images.fashion_normalize import norm
from experiments.images.fashion_rank import PENALTY, RANK, STEPS
from htemtl.model import PreparedTasks


def _batches(images, batch_size):
    if (not isinstance(batch_size, (int, np.integer)) or batch_size <= 0
            or images.ndim != 2 or not images.size):
        raise ValueError("Expected a nonempty matrix and a positive integer batch size")
    batch_size = int(batch_size)
    for i in range(0, len(images), batch_size):
        yield slice(i, min(i + batch_size, len(images)))


@dataclass
class FashionPredictor:
    """One row of decision scores per query, one column per binary task."""
    origin: np.ndarray
    radius: float
    anchors: np.ndarray
    anchor_norms: np.ndarray
    temperature: float
    coefficients: np.ndarray
    precise: np.ndarray
    bias: np.ndarray

    def _scores(self, features):
        if (features.shape[1] != len(self.origin) or features.dtype.kind != "f"
                or not np.isfinite(features).all()):
            raise ValueError("Descriptor dimension or values do not match model")
        x = features - self.origin
        x *= (self.radius / norm(x))**.8
        k = x @ self.anchors.T
        k -= .5*((x*x).sum(1)[:, None] + self.anchor_norms)
        k *= self.temperature
        np.exp(k, out=k)
        if k.dtype == np.float64:
            return k @ self.precise + self.bias
        scores = k @ self.coefficients + self.bias
        # Revisit near-boundary dot products in double precision. The
        # kernel entries are bounded by one up to rounding. This margin
        # is a heuristic, not a guarantee of bitwise equality.
        margin = 8*np.finfo(np.float32).eps*np.abs(self.precise).sum(0)
        ambiguous = (np.abs(scores) <= margin).any(axis=1)
        if ambiguous.any():
            scores[ambiguous] = k[ambiguous] @ self.precise + self.bias
        return scores

    def _predict(self, x, batch_size, encoder):
        if x.ndim != 2:
            raise ValueError("Expected a two-dimensional query")
        batches = _batches(x, batch_size)
        out = np.empty((len(x), len(self.bias)))
        for sl in batches:
            out[sl] = self._scores(encoder(x[sl]))
        return out

    def predict(self, images, batch_size=2048):
        """Score flattened raw 28 × 28 images in the original 0–255 scale."""
        images = np.asarray(images)
        if (images.ndim != 2 or images.shape[1] != 784 or not images.size
                or images.dtype.kind not in "iuf" or not np.isfinite(images).all()
                or images.min() < 0 or images.max() > 255):
            raise ValueError("Use a nonempty matrix of flat 28x28 images at scale 0–255")
        return self._predict(images, batch_size, multiscale)

    def predict_encoded(self, features, batch_size=2048):
        """Score cached mixed descriptors when comparing several fitted models."""
        return self._predict(np.asarray(features), batch_size, np.asarray)


def _fit(features, y, depth, rank):
    """Compose the KPCA projection with the fitted weight matrix."""
    if depth not in (1, 2) or y.ndim != 2 or not y.size or len(features) != y.size:
        raise ValueError("Use depth 1 or 2 and aligned task arrays")
    _, temperature, fraction = SELECTED
    origin = features.mean(0)
    anchors = features - origin
    lengths = norm(anchors)
    radius = np.sqrt(np.mean(lengths**2))
    anchors *= (radius/lengths)**.8
    a, mean, basis = _projection(anchors, rank, temperature, whitening=.48)
    a = a.reshape(*y.shape, rank)
    local = a.mean(axis=1, keepdims=True) * fraction
    scale = np.sqrt(np.mean((a-local)**2, axis=(1, 2), keepdims=True)).clip(min=1.e-12)
    x = np.ones((*y.shape, rank+1))
    x[:, :, :-1] = (a-local) / scale
    problem = PreparedTasks(x, y)
    start = problem.stl(.1, 50)
    model = problem.fit(*PENALTY, init=start, max_iter=STEPS)
    if depth == 2:
        model = problem.fit(*PENALTY, depth=2, init=model, max_iter=STEPS)

    # Scores = ((K - mean) H basis - local) (W / scale) + intercept,
    # with H the row-centering operator. Absorb H and both shifts once.
    weights = model.W[:-1] / scale[:, 0, 0]
    beta = basis.astype(float) @ weights
    beta -= beta.mean(0)
    bias = model.W[-1] - mean @ beta - np.sum(local[:, 0].T * weights, axis=0)
    return FashionPredictor(origin, radius, anchors, (anchors*anchors).sum(1),
                            temperature, beta.astype(anchors.dtype), beta, bias)


def fit_fashion(images, labels, *, depth=2, rank=RANK):
    """Fit T binary tasks on (T,n,784) training images and (T,n) labels."""
    x, y = np.asarray(images), np.asarray(labels)
    if (x.ndim != 3 or x.shape[-1] != 784 or x.shape[:2] != y.shape or not y.size
            or x.dtype.kind not in "iuf" or y.dtype.kind not in "biuf"
            or not np.isfinite(x).all() or x.min() < 0 or x.max() > 255
            or not isinstance(rank, (int, np.integer)) or not 0 < rank < y.size):
        raise ValueError("Check pixel range, aligned task shapes and KPCA rank")
    return _fit(multiscale(x.reshape(-1, 784)), y, depth, rank)
