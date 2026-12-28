"""MATLAB/Octave bridge for fit_htemtl.m. No pickle or shell evaluation."""
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from htemtl import fit


def cells(values):
    result = np.empty((1, len(values)), dtype=object)
    for i, matrix in enumerate(values):
        result[0, i] = matrix
    return result


def run(directory):
    data = loadmat(directory / 'input.mat', struct_as_record=False)
    options = {}
    raw = data['options'].item()
    for key in raw._fieldnames:
        value = float(getattr(raw, key).item())
        if key in ('hidden', 'regression'):
            if value not in (0., 1.):
                raise ValueError(f"{key} should be logical")
            value = bool(value)
        elif key in ('depth', 'max_iter'):
            if not value.is_integer():
                raise ValueError(f"{key} should be integral")
            value = int(value)
        options[key] = value
    result = fit(data['X'].ravel(order='F'), data['y'].ravel(order='F'), **options)
    savemat(directory / 'output.mat', dict(
        W=result.W, W1=result.W1, Z=cells(result.Z), L=cells(result.L),
        nit=result.nit, objective=result.objective, converged=result.converged))


if __name__ == '__main__':
    run(Path(os.environ['HTEMTL_MAT_DIR']))
