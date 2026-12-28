"""MATLAB/Octave bridge for fit_htemtl.m. No pickle or shell evaluation."""
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from htemtl import SharedTasks, fit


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
        if key in ('hidden', 'regression', 'wide', 'compact'):
            if value not in (0., 1.):
                raise ValueError(f"{key} should be logical")
            value = bool(value)
        elif key in ('depth', 'max_iter'):
            if not value.is_integer():
                raise ValueError(f"{key} should be integral")
            value = int(value)
        options[key] = value
    x, y = data['X'], data['y']
    wide = options.pop('wide', False)
    compact = options.pop('compact', wide)
    shared = x.dtype != object
    if not shared:
        x, y = x.ravel(order='F'), y.ravel(order='F')
    if shared:
        if wide:
            raise ValueError("The wide option is for cell inputs only")
        tasks = SharedTasks(x, y, regression=options.pop('regression', False))
        result = tasks.fit(compact=compact, **options)
    elif wide:
        from wide import WideTasks
        if not compact:
            raise ValueError("Wide fits always return factor maps")
        result = WideTasks(x, y, regression=options.pop('regression', False)).fit(**options)
    else:
        result = fit(x, y, compact=compact, **options)
    out = dict(W=result.W, W1=result.W1, nit=result.nit, objective=result.objective,
               converged=result.converged, compact=compact)
    for key, maps in [('Z', result.Z), ('L', result.L)]:
        if compact:
            out[key + '_left'] = cells([a.left for a in maps])
            out[key + '_right'] = cells([a.right for a in maps])
        else:
            out[key] = cells(maps)
    savemat(directory / 'output.mat', out)


if __name__ == '__main__':
    run(Path(os.environ['HTEMTL_MAT_DIR']))
