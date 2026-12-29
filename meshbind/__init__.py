# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Array-based geometry for MeshBind."""

from .alignment import Alignment, ViewPrediction, align_view, search_alignment, select_views
from .binding import Binding, bind_points_to_mesh_once, recover_points_from_binding
from .flow import (
    DEFAULT_HUMAN_TYPES,
    LEGACY_HUMAN_TYPES,
    Box,
    FlowResult,
    MeshUpdate,
    compute_scene_flow_pair,
)

__all__ = [
    "Alignment",
    "Binding",
    "Box",
    "DEFAULT_HUMAN_TYPES",
    "FlowResult",
    "LEGACY_HUMAN_TYPES",
    "MeshUpdate",
    "ViewPrediction",
    "align_view",
    "bind_points_to_mesh_once",
    "compute_scene_flow_pair",
    "recover_points_from_binding",
    "search_alignment",
    "select_views",
]
