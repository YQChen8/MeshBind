# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Geometry after multi-view body inference, MeshBind §IV-A."""

from dataclasses import dataclass
from itertools import permutations, product
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree

from ._arrays import finite, pose, xyz


@dataclass(frozen=True)
class ViewPrediction:
    """Camera-space geometry, including the predicted camera translation."""

    object_id: str
    view: str
    area_px2: float
    vertices_cam: np.ndarray
    keypoints_cam: np.ndarray
    extrinsic: np.ndarray


@dataclass(frozen=True)
class Alignment:
    """A single convention to reuse across a scene."""

    lidar_to_camera: bool
    permutation: tuple[int, int, int]
    signs: tuple[int, int, int]
    mean_distance_m: float


def select_views(predictions: Iterable[ViewPrediction], min_area_px2: float = 0.0):
    """Keep the largest positive-area box per object. First view wins ties.

    Set min_area_px2=25 for the original image-loader filter.
    """
    if not np.isfinite(min_area_px2) or min_area_px2 < 0:
        raise ValueError("min_area_px2 must be nonnegative and finite")
    selected = {}
    for item in predictions:
        if not np.isfinite(item.area_px2) or item.area_px2 <= 0 or item.area_px2 < min_area_px2:
            continue
        previous = selected.get(item.object_id)
        if previous is None or previous.area_px2 < item.area_px2:
            selected[item.object_id] = item
    return selected


def _to_lidar(points, camera_to_lidar, permutation, signs):
    corrected = points[:, permutation] * signs
    return corrected @ camera_to_lidar[:3, :3].T + camera_to_lidar[:3, 3]


def search_alignment(
    views: Iterable[ViewPrediction], lidar_xyz, *, max_points: int | None = None, seed: int = 0
) -> Alignment:
    """Evaluate all 96 convention choices on one scene sample using Eq. (1).

    Use the full cloud by default. For the earlier research pipeline's sampling
    policy, set max_points=150_000 and seed=0. Reuse the result for the scene.
    """
    lidar = xyz(lidar_xyz, "lidar_xyz")
    if len(lidar) == 0:
        raise ValueError("alignment requires a nonempty LiDAR cloud")
    if max_points is not None and (not isinstance(max_points, (int, np.integer)) or max_points < 1):
        raise ValueError("max_points must be a positive integer or None")
    if max_points is not None and len(lidar) > max_points:
        sample = np.random.default_rng(seed).choice(len(lidar), max_points, replace=False)
        lidar = lidar[sample]
    tree = cKDTree(lidar)
    inputs = [
        (xyz(v.keypoints_cam, "keypoints_cam"), pose(v.extrinsic, "extrinsic")) for v in views
    ]
    if not inputs or any(len(points) == 0 for points, _ in inputs):
        raise ValueError("alignment requires at least one keypoint per selected view")

    best = None
    for invert in (True, False):
        transforms = [np.linalg.inv(t) if invert else t for _, t in inputs]
        for axes in permutations(range(3)):
            for signs in product((-1, 1), repeat=3):
                errors = []
                for (joints, _), transform in zip(inputs, transforms):
                    query = _to_lidar(joints, transform, axes, signs)
                    errors.append(tree.query(query)[0].mean())
                score = float(np.mean(errors))
                if best is None or score < best.mean_distance_m:
                    best = Alignment(invert, axes, signs, score)
    return best


def align_view(view: ViewPrediction, alignment: Alignment, box_center=None, *, anchor="centroid"):
    """Return LiDAR-space vertices and joints after a shared optional translation.

    With a box centre, align the vertex centroid by default. Select
    anchor="bbox_center" for the original pipeline's axis-aligned bounds centre.
    """
    transform = pose(view.extrinsic, "extrinsic")
    if alignment.lidar_to_camera:
        transform = np.linalg.inv(transform)
    args = transform, alignment.permutation, alignment.signs
    vertices = _to_lidar(xyz(view.vertices_cam, "vertices_cam"), *args)
    joints = _to_lidar(xyz(view.keypoints_cam, "keypoints_cam"), *args)
    if not len(vertices) or not len(joints):
        raise ValueError("vertices and keypoints must both be nonempty")
    if box_center is not None:
        if anchor == "bbox_center":
            center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        elif anchor == "centroid":
            center = vertices.mean(axis=0)
        elif anchor == "keypoints":
            center = joints.mean(axis=0)
        else:
            raise ValueError("anchor must be bbox_center, centroid or keypoints")
        shift = finite(box_center, "box_center", (3,)) - center
        vertices += shift
        joints += shift
    return vertices, joints
