"""Prepare the official AwA2 ZIP downloads for attribute prediction."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np


def _read(folder, archive, filename, dtype):
    with ZipFile(Path(folder) / archive) as z:
        with z.open("Animals_with_Attributes2/" + filename) as f:
            return np.loadtxt(f, dtype=dtype)


def animals(folder):
    root = 'Features/ResNet101/AwA2-'
    labels = _read(folder, 'AwA2-features.zip', root+'labels.txt', int)
    table = _read(folder, 'AwA2-base.zip', 'predicate-matrix-binary.txt', int)
    if table.shape != (50, 85) or labels.min() != 1 or labels.max() != 50:
        raise ValueError('Unexpected attribute matrix or species IDs')
    features = _read(folder, 'AwA2-features.zip', root+'features.txt', np.float32)
    if features.shape != (len(labels), 2048) or not np.isfinite(features).all():
        raise ValueError('Invalid ResNet101 features')
    return features, table[labels - 1].astype(np.int8)
