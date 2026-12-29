# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Ego, box and mesh replacement for a frame pair, MeshBind §IV-C."""

from dataclasses import dataclass
from typing import Collection, Mapping

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ._arrays import finite, pose, xyz
from .binding import Binding, bind_points_to_mesh_once, recover_points_from_binding

# The annotation categories in §V-A are distinct from the evaluation regimes.
LEGACY_HUMAN_TYPES = ("Pedestrian", "Child")
DEFAULT_HUMAN_TYPES = (
    "Pedestrian",
    "Child",
    "BabyCart",
    "BicycleRider",
    "ScooterRider",
    "MotorcycleRider",
    "BicycleGroup",
    "RoadWorker",
)


@dataclass(frozen=True)
class Box:
    """An oriented box with full side lengths in metres and Euler angles in radians."""

    category: str
    center: np.ndarray
    extent: np.ndarray
    rotation_xyz: np.ndarray

    def __post_init__(self):
        for name in ("center", "extent", "rotation_xyz"):
            object.__setattr__(self, name, finite(getattr(self, name), name, (3,)))
        if np.any(self.extent <= 0):
            raise ValueError("box side lengths must be positive")

    @property
    def rotation_matrix(self):
        """Local box coordinates to LiDAR coordinates, for column vectors."""
        return Rotation.from_euler("XYZ", self.rotation_xyz).as_matrix()

    def contains(self, points, *, for_binding=False, legacy_box_rotation=False):
        """Use the same oriented crop for box and mesh layers by default."""
        legacy_crop = for_binding and legacy_box_rotation
        axes = (
            Rotation.from_euler("xyz", self.rotation_xyz).as_matrix()
            if legacy_crop
            else self.rotation_matrix
        )
        local = (xyz(points, "points") - self.center) @ axes
        margin = 1e-6 if legacy_crop else 0.0
        return np.all(np.abs(local) <= self.extent / 2 + margin, axis=1)


@dataclass(frozen=True)
class MeshUpdate:
    """One object's source bindings and its target mesh in target LiDAR coordinates."""

    binding: Binding
    target_vertices: np.ndarray
    target_faces: np.ndarray
    source_indices: np.ndarray | None = None

    @classmethod
    def from_box(
        cls,
        points,
        box,
        source_vertices,
        target_vertices,
        faces,
        *,
        legacy_box_rotation: bool = False,
        **options,
    ):
        """Bind in-box returns and keep exact full-cloud row IDs, including duplicates.

        Pass legacy_box_rotation=True here and to compute_scene_flow_pair to
        reproduce the fixed-axis binding crop and earlier Euler difference update.
        """
        source = xyz(points, "points")
        rows = np.flatnonzero(
            box.contains(source, for_binding=True, legacy_box_rotation=legacy_box_rotation)
        )
        binding = bind_points_to_mesh_once(source[rows], source_vertices, faces, **options)
        return cls(binding, target_vertices, faces, rows[binding.point_idx])


@dataclass(frozen=True)
class FlowResult:
    """Per-source-point float32 displacements and winning layer (1, 2 or 3)."""

    flow: np.ndarray
    layer: np.ndarray


def compute_scene_flow_pair(
    points_xyz,
    source_pose,
    target_pose,
    source_boxes: Mapping[str, Box] | None = None,
    target_boxes: Mapping[str, Box] | None = None,
    meshes: Mapping[str, MeshUpdate] | None = None,
    *,
    human_types: Collection[str] = DEFAULT_HUMAN_TYPES,
    bind_replace_max_dist_m: float = 0.05,
    legacy_box_rotation: bool = False,
) -> FlowResult:
    """Compute target-frame positions minus source-frame positions in source order.

    Poses map LiDAR coordinates into world coordinates. Each box is expressed in
    its own LiDAR frame. Keys are track IDs shared between the two frames.

    The default maps through the local coordinates of the matched boxes.
    For the earlier pair script, pass human_types=LEGACY_HUMAN_TYPES and use
    legacy_box_rotation=True here and in MeshUpdate.from_box.
    """
    if not np.isfinite(bind_replace_max_dist_m) or bind_replace_max_dist_m < 0:
        raise ValueError("bind_replace_max_dist_m must be nonnegative and finite")
    if isinstance(human_types, str):
        raise TypeError("human_types must be a collection of category names")
    source = xyz(points_xyz, "points_xyz")
    src = pose(source_pose, "source_pose")
    tgt = pose(target_pose, "target_pose")
    source_boxes = source_boxes or {}
    target_boxes = target_boxes or {}

    # L1. Transform the source cloud to world coordinates and back to target LiDAR.
    world = source @ src[:3, :3].T + src[:3, 3]
    prediction = (world - tgt[:3, 3]) @ tgt[:3, :3]
    layer = np.ones(len(source), dtype=np.uint8)

    # L2. Rotate source points around their source box centre, then recenter.
    for key, box in source_boxes.items():
        if key not in target_boxes:
            continue
        target = target_boxes[key]
        inside = box.contains(source)
        if legacy_box_rotation:
            delta = box.rotation_xyz - target.rotation_xyz
            row_rotation = Rotation.from_euler("XYZ", delta).as_matrix()
        else:
            # Eq. (6) with row vectors. Preserve each source point's local
            # coordinates under arbitrary roll, pitch and yaw at both times.
            row_rotation = box.rotation_matrix @ target.rotation_matrix.T
        prediction[inside] = (source[inside] - box.center) @ row_rotation + target.center
        layer[inside] = 2

    # L3. Use exact indices for new bindings. Independently stored bindings may
    # need a nearest-neighbour match to the source cloud.
    tree = None
    for key, update in (meshes or {}).items():
        if key not in source_boxes or source_boxes[key].category not in human_types:
            continue
        binding = update.binding
        recovered = recover_points_from_binding(
            binding, update.target_vertices, update.target_faces
        )
        if not len(source) or not len(recovered):
            continue
        if update.source_indices is None:
            if tree is None:
                tree = cKDTree(source)
            distances, indices = tree.query(binding.point_xyz)
        else:
            indices = np.asarray(update.source_indices)
            if (
                indices.shape != (len(recovered),)
                or indices.dtype.kind not in "iu"
                or np.any(indices < 0)
                or np.any(indices >= len(source))
            ):
                raise ValueError("source_indices must identify one source row per binding")
            distances = np.linalg.norm(source[indices] - binding.point_xyz, axis=1)
        accepted = np.isfinite(recovered).all(axis=1) & (distances <= bind_replace_max_dist_m)
        # If multiple stored returns match the same source row, keep the closest.
        candidates = np.flatnonzero(accepted)
        ordered = candidates[np.argsort(distances[candidates], kind="stable")]
        rows, first = np.unique(indices[ordered], return_index=True)
        prediction[rows] = recovered[ordered[first]]
        layer[rows] = 3

    return FlowResult((prediction - source).astype(np.float32), layer)
