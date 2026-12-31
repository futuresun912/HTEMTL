"""Small-batch mixed gradients and reusable predictors for Fashion-MNIST."""
import numpy as np
from scipy.ndimage import gaussian_filter

from experiments.images.fashion_normalize import norm
from experiments.images.fashion_predict import _fit
from experiments.images.fashion_rank import RANK


def _cells():
    pos = np.arange(28, dtype=np.float32)
    offset = pos[::2, None] + .5 - pos
    weights = np.exp(-.5 * (offset / .8)**2)
    weights /= weights.sum(1, keepdims=True)
    # A common binary scale moves tiny filter products into normal float32
    # range. There are two pooling passes, so the stabilizer scales twice.
    return weights * np.float32(2.**56)


_CELLS = _cells()
_STABILIZER = np.float32(.03 * 2.**112)
_BLOCK = 16


def _descriptor(gray, votes, base, smooth):
    if smooth:
        gray = gaussian_filter(gray, (0, .55, .55))
    dy, dx = np.gradient(gray, axis=(1, 2))
    angle = np.arctan2(dy, dx).ravel()
    angle *= 8 / np.pi
    left = np.floor(angle)
    # Match the two original encoders' different arithmetic for interpolation.
    if smooth:
        magnitude = np.hypot(dy, dx).ravel()
        fraction = angle.astype(float) - left
    else:
        magnitude = np.sqrt(dy*dy + dx*dx).ravel()
        fraction = angle - left

    left = left.astype(np.int32)
    votes.fill(0.)
    votes[base + (left & 15)] = (1 - fraction) * magnitude
    votes[base + ((left + 1) & 15)] = fraction * magnitude
    n = len(gray)
    vertical = _CELLS @ votes.reshape(n, 28, 28*16)
    hist = _CELLS @ vertical.reshape(n, 14, 28, 16)
    hist /= hist.sum(axis=-1, keepdims=True) + _STABILIZER
    np.sqrt(hist, out=hist)

    # Reflection maps bins 0..8 to 8..0 and 9..15 to 15..9.
    folded = hist[:, :, :7].copy()
    mirror = hist[:, :, :6:-1]
    folded[..., :9] += mirror[..., 8::-1]
    folded[..., 9:] += mirror[..., :8:-1]
    features = folded.reshape(n, -1)
    features /= norm(features)
    return features


def multiscale_fast(images):
    """Encode raw rows at scale 0–255. Nothing is fitted across images."""
    images = np.asarray(images)
    if (images.ndim != 2 or not images.size or images.shape[1] != 784
            or images.dtype.kind not in 'iuf' or not np.isfinite(images).all()
            or images.min() < 0 or images.max() > 255):
        raise ValueError("Expected nonempty flattened 28x28 images at scale 0–255")
    n = min(_BLOCK, len(images))
    base = np.arange(n*784, dtype=np.int32) * 16
    votes = np.empty(n*784*16, dtype=np.float32)
    result = np.empty((len(images), 14*7*16), dtype=np.float32)
    for i in range(0, len(images), n):
        gray = images[i:i+n].astype(np.float32, order='C').reshape(-1, 28, 28)
        gray /= 255.
        gray /= gray.std((1, 2), keepdims=True).clip(min=.05)
        scratch = votes[:gray.size*16]
        index = base[:gray.size]
        f = _descriptor(gray, scratch, index, True)
        f += _descriptor(gray, scratch, index, False)
        result[i:i+len(gray)] = f / norm(f)
    return result


def fit_fast(images, labels, *, depth=2, rank=RANK):
    """Fit T binary tasks with raw (T,n,784) images and (T,n) labels."""
    x, y = np.asarray(images), np.asarray(labels)
    if (x.ndim != 3 or x.shape[-1] != 784 or x.shape[:2] != y.shape
            or not y.size or y.dtype.kind not in 'biuf'
            or not isinstance(rank, (int, np.integer)) or not 0 < rank < y.size):
        raise ValueError("Check aligned task shapes and KPCA rank")
    return _fit(multiscale_fast(x.reshape(-1, 784)), y, depth, rank)


def predict_fast(model, images, batch_size=2048):
    """Score raw (n,784) rows with any fitted FashionPredictor."""
    return model._predict(np.asarray(images), batch_size, multiscale_fast)
