"""Reusable signed CIFAR-10 predictor with the PCA projection absorbed into W."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from experiments.images.cifar_signed import HP, SELECTED, signed
from htemtl.model import PreparedTasks


@dataclass
class CifarPredictor:
    """One column per binary task. No fitted image descriptors are retained."""
    weights: np.ndarray
    bias: np.ndarray
    bins: int

    def predict(self, images, *, batch_size=512):
        """Return signed scores for each query and task."""
        x = np.asarray(images)
        if (not isinstance(batch_size, (int, np.integer)) or batch_size <= 0
                or x.ndim != 2 or not x.size):
            raise ValueError("Use a nonempty query matrix and a positive integer batch size")
        out = np.empty((len(x), len(self.bias)))
        batch_size = int(batch_size)
        for i in range(0, len(x), batch_size):
            sl = slice(i, i+batch_size)
            out[sl] = signed(x[sl], self.bins) @ self.weights + self.bias
        return out


def _fold(embedded, ids, labels, depth, fraction):
    task = embedded[ids]
    shift = fraction*task.mean(1, keepdims=True)
    task -= shift
    scale = np.sqrt((task**2).mean((1, 2))).clip(min=1.e-12)
    features = np.ones((*ids.shape, task.shape[-1]+1))
    features[:, :, :-1] = task / scale[:, None, None]
    problem = PreparedTasks(features, labels)
    initial = problem.stl(1., 30)
    m = problem.fit(*HP, init=initial, max_iter=25, compact=True)
    if depth == 2:
        m = problem.fit(*HP, init=m, depth=2, max_iter=25, compact=True)
    w = m.W[:-1] / scale
    bias = m.W[-1] - np.sum(shift[:, 0].T*w, axis=0)
    return w, bias


def fit_cifar(images, task_ids, labels, *, depth=2, rank=210):
    """Fit with raw planar RGB images and a T×n index and label matrix.

    Only images named by task_ids are used. Repeated training IDs are
    counted once in PCA, and separately for each task's loss.
    """
    images, ids, y = map(np.asarray, (images, task_ids, labels))
    if (images.ndim != 2 or images.shape[1] != 3072 or ids.ndim != 2 or not ids.size
            or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= len(images)
            or ids.shape != y.shape or y.dtype.kind not in 'biuf' or depth not in (1, 2)):
        raise ValueError("Use aligned task IDs and targets with depth 1 or 2")
    selected, positions = np.unique(ids, return_inverse=True)
    bins, power, fraction = SELECTED
    d = bins*64 + 320
    if not isinstance(rank, (int, np.integer)) or not 0 < rank <= min(d, len(selected)-1):
        raise ValueError("Check rank against unique training count and descriptor dimension")
    x = signed(images[selected], bins)
    origin = x.mean(0)
    x -= origin
    e, v = eigh(x.T @ x, subset_by_index=(d-int(rank), d-1))
    if e[0] <= 0.:
        raise ValueError("The requested PCA rank exceeds the training rank")
    e /= len(x)
    divisor = (e/e.mean())**power
    w, bias = _fold((x @ v)/divisor, positions.reshape(ids.shape), y, depth, fraction)
    weights = v @ (w/divisor[:, None])
    return CifarPredictor(weights, bias-origin @ weights, bins)
