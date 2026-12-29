# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Local-frame point binding and recovery, MeshBind §IV-B."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ._arrays import topology, xyz

_MIN_NORMAL = 1e-6


@dataclass(frozen=True)
class Binding:
    """Rows describe retained returns in the input array's original order."""

    point_idx: np.ndarray
    point_xyz: np.ndarray
    face_idx: np.ndarray
    bary: np.ndarray
    residual_local_t1t2n: np.ndarray
    bind_dist_m: np.ndarray
    faces: np.ndarray
    n_vertices: int

    def weights(self, alpha: float = 10.0) -> np.ndarray:
        """Return optional reliability weights, without changing the flow."""
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be nonnegative and finite")
        return np.exp(-alpha * self.bind_dist_m)


def _dot(a, b):
    return np.einsum("...j,...j->...", a, b)


def _normals(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def _frames(triangles):
    """Return row-stacked orthonormal axes (t1, t2, n) for valid faces."""
    tangent = triangles[:, 1] - triangles[:, 0]
    normal = _normals(triangles)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return np.stack((tangent, np.cross(normal, tangent), normal), axis=1)


def _closest(points, triangles):
    """Project onto the face interior or the nearest clamped edge segment."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    area_sq = _dot(normal, normal)
    v = _dot(np.cross(points - a, c - a), normal) / area_sq
    w = _dot(np.cross(b - a, points - a), normal) / area_sq
    bary = np.column_stack((1 - v - w, v, w))
    outside = np.any(bary < 0, axis=1)
    if outside.any():
        # The three segment projections cover the three edges and three vertices.
        starts = triangles[outside]
        edges = np.roll(starts, -1, axis=1) - starts
        offsets = points[outside, None] - starts
        t = np.clip(_dot(offsets, edges) / _dot(edges, edges), 0, 1)
        delta = offsets - t[:, :, None] * edges
        edge_id = np.argmin(_dot(delta, delta), axis=1)
        rows = np.flatnonzero(outside)
        length = t[np.arange(len(rows)), edge_id]
        bary[rows] = 0.0
        bary[rows, edge_id] = 1 - length
        bary[rows, (edge_id + 1) % 3] = length
    anchors = np.einsum("ij,ijk->ik", bary, triangles)
    return bary, points - anchors


def bind_points_to_mesh_once(
    points_xyz,
    vertices_xyz,
    faces,
    *,
    max_face_candidates: int = 16,
    max_bind_dist_m: float = 0.25,
) -> Binding:
    """Bind a single object's source points. Distances are in metres.

    Candidate selection uses the nearest face centroids. Set max_face_candidates
    to the number of faces for an exhaustive closest-triangle search.
    """
    points = xyz(points_xyz, "points_xyz")
    vertices = xyz(vertices_xyz, "vertices_xyz")
    faces = topology(faces, len(vertices)).copy()
    if not isinstance(max_face_candidates, (int, np.integer)) or max_face_candidates < 1:
        raise ValueError("max_face_candidates must be a positive integer")
    if not np.isfinite(max_bind_dist_m) or max_bind_dist_m < 0:
        raise ValueError("max_bind_dist_m must be nonnegative and finite")

    triangles = vertices[faces]
    valid = np.flatnonzero(np.linalg.norm(_normals(triangles), axis=1) >= _MIN_NORMAL)
    k = min(max_face_candidates, len(valid))
    chosen = np.full(len(points), -1, dtype=np.intp)
    bary = np.empty_like(points)
    offsets = np.empty_like(points)
    distances = np.full(len(points), np.inf)
    if k and len(points):
        tree = cKDTree(triangles[valid].mean(axis=1))
        # Bound scratch memory even when a scan has many more points than faces.
        batch_size = max(1, 32768 // k)
        for start in range(0, len(points), batch_size):
            batch = slice(start, start + batch_size)
            p = points[batch]
            nearest = tree.query(p, k=k)[1].reshape(-1)
            ids = valid[nearest]
            bc, delta = _closest(np.repeat(p, k, axis=0), triangles[ids])
            d2 = _dot(delta, delta)
            best = np.argmin(d2.reshape(-1, k), axis=1) + k * np.arange(len(p))
            chosen[batch] = ids[best]
            bary[batch] = bc[best]
            offsets[batch] = delta[best]
            distances[batch] = np.sqrt(d2[best])

    indices = np.flatnonzero(distances <= max_bind_dist_m)
    face_idx = chosen[indices]
    frames = _frames(triangles[face_idx])
    local = np.einsum("ijk,ik->ij", frames, offsets[indices])
    return Binding(
        indices,
        points[indices],
        face_idx,
        bary[indices],
        local,
        distances[indices],
        faces,
        len(vertices),
    )


def recover_points_from_binding(binding: Binding, vertices_xyz, faces=None) -> np.ndarray:
    """Transport retained points to a mesh with corresponding vertex indices.

    Supplying target faces checks the complete topology, including winding.
    If a target face collapses, its point rows are NaN for box/ego fallback.
    """
    vertices = xyz(vertices_xyz, "vertices_xyz")
    if len(vertices) != binding.n_vertices:
        raise ValueError("source and target vertex counts differ")
    if faces is not None and not np.array_equal(topology(faces, len(vertices)), binding.faces):
        raise ValueError("source and target faces must have identical order and winding")
    tri = vertices[binding.faces[binding.face_idx]]
    valid = np.linalg.norm(_normals(tri), axis=1) >= _MIN_NORMAL
    result = np.full((len(tri), 3), np.nan)
    anchors = np.einsum("ij,ijk->ik", binding.bary[valid], tri[valid])
    offsets = np.einsum("ij,ijk->ik", binding.residual_local_t1t2n[valid], _frames(tri[valid]))
    result[valid] = anchors + offsets
    return result
