# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Shared geometric input checks."""

import numpy as np


def finite(value, name, shape):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name} must have shape {shape} and finite entries")
    return array


def xyz(value, name):
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite (N, 3) array")
    return array


def topology(faces, n_vertices):
    indices = np.asarray(faces)
    if indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu":
        raise ValueError("faces must be an integer (F, 3) array")
    if indices.size and (indices.min() < 0 or indices.max() >= n_vertices):
        raise ValueError("face index outside vertex array")
    return indices.astype(np.intp, copy=False)


def pose(value, name):
    transform = finite(value, name, (4, 4))
    rotation = transform[:3, :3]
    if not (
        np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0)
        and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0)
        and np.linalg.det(rotation) > 0
    ):
        raise ValueError(f"{name} must be a rigid homogeneous transform")
    return transform
