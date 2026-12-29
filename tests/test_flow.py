# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from scipy.spatial.transform import Rotation

from meshbind import (
    DEFAULT_HUMAN_TYPES,
    LEGACY_HUMAN_TYPES,
    Box,
    MeshUpdate,
    compute_scene_flow_pair,
)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.src = np.eye(4)
        self.tgt = np.eye(4)
        self.tgt[0, 3] = 1
        self.p = np.array([[0.2, 0.3, 0.1], [0.2, 0.3, 0.4], [4, 2, 1]])
        self.box = Box("Pedestrian", [0, 0, 0], [2, 2, 2], [0, 0, 0])
        self.src_boxes = {"a": self.box}
        self.tgt_boxes = {"a": replace(self.box, center=[0.5, 0, 0])}
        self.v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        self.w = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]])
        self.f = [[0, 1, 2]]
        self.mesh = MeshUpdate.from_box(self.p, self.box, self.v, self.w, self.f)

    def pair(self, update):
        return compute_scene_flow_pair(
            self.p, self.src, self.tgt, self.src_boxes, self.tgt_boxes, {"a": update}
        )

    def test_ordered_replacement_and_fallback(self):
        result = self.pair(self.mesh)
        assert_array_equal(result.layer, [3, 2, 1])
        assert_allclose(result.flow, [[0, -0.4, 0.2], [0.5, 0, 0], [-1, 0, 0]])
        self.assertEqual(result.flow.dtype, np.float32)
        collapse = replace(self.mesh, target_vertices=np.zeros_like(self.v))
        assert_array_equal(self.pair(collapse).layer, [2, 2, 1])

    def test_background_and_unmatched_tracks(self):
        self.tgt[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = compute_scene_flow_pair([[2, 1, 0]], self.src, self.tgt, self.src_boxes)
        assert_allclose(result.flow, [[-1, -2, 0]])
        empty = compute_scene_flow_pair(np.empty((0, 3)), self.src, self.tgt)
        self.assertEqual(empty.flow.shape, (0, 3))

    def test_box_rotation_and_category_gate(self):
        self.tgt_boxes["a"] = replace(self.box, rotation_xyz=[0, 0, np.pi / 2])
        self.src_boxes["a"] = replace(self.box, category="Car")
        result = self.pair(self.mesh)
        assert_array_equal(result.layer, [2, 2, 1])
        assert_allclose(result.flow[0], [-0.5, -0.1, 0])

    def test_independent_bindings_respect_rematch_distance(self):
        update = replace(self.mesh, source_indices=None)
        self.p[0, 1] += 0.04
        assert_array_equal(self.pair(update).layer, [3, 2, 1])
        self.p[0, 1] += 0.02
        assert_array_equal(self.pair(update).layer, [2, 2, 1])

    def test_duplicate_returns_keep_their_own_indices(self):
        self.p = np.repeat(self.p[:1], 2, axis=0)
        update = MeshUpdate.from_box(self.p, self.box, self.v, self.w, self.f)
        assert_array_equal(self.pair(update).layer, [3, 3])

    def test_invalid_binding_indices_and_box_dimensions(self):
        with self.assertRaises(ValueError):
            self.pair(replace(self.mesh, source_indices=np.array([-1])))
        with self.assertRaises(ValueError):
            replace(self.box, extent=[1, 0, 2])

    def test_eight_annotation_categories_and_two_category_override(self):
        expected = (
            "Pedestrian",
            "Child",
            "BabyCart",
            "BicycleRider",
            "ScooterRider",
            "MotorcycleRider",
            "BicycleGroup",
            "RoadWorker",
        )
        self.assertEqual(DEFAULT_HUMAN_TYPES, expected)
        self.assertEqual(LEGACY_HUMAN_TYPES, ("Pedestrian", "Child"))
        for category in expected:
            with self.subTest(category=category):
                self.src_boxes["a"] = replace(self.box, category=category)
                self.tgt_boxes["a"] = replace(self.tgt_boxes["a"], category=category)
                assert_array_equal(self.pair(self.mesh).layer, [3, 2, 1])
                result = compute_scene_flow_pair(
                    self.p,
                    self.src,
                    self.tgt,
                    self.src_boxes,
                    self.tgt_boxes,
                    {"a": self.mesh},
                    human_types=LEGACY_HUMAN_TYPES,
                )
                first = 3 if category in ("Pedestrian", "Child") else 2
                assert_array_equal(result.layer, [first, 2, 1])

    def test_arbitrary_pose_preserves_local_box_coordinates(self):
        rng = np.random.default_rng(11)
        local = rng.uniform(-0.9, 0.9, (37, 3))
        for _ in range(12):
            angles = rng.uniform(-1.2, 1.2, (2, 3))
            src, tgt = [
                replace(self.box, center=rng.normal(size=3), rotation_xyz=a) for a in angles
            ]
            p = Rotation.from_euler("XYZ", angles[0]).apply(local) + src.center
            target = Rotation.from_euler("XYZ", angles[1]).apply(local) + tgt.center
            args = p, self.src, self.tgt, {"x": src}, {"x": tgt}
            result = compute_scene_flow_pair(*args)
            assert_array_equal(result.layer, np.full(len(p), 2))
            assert_allclose(p + result.flow, target, atol=5e-7, rtol=0)
            old = compute_scene_flow_pair(*args, legacy_box_rotation=True)
            delta = Rotation.from_euler("XYZ", angles[0] - angles[1])
            reference = delta.inv().apply(p - src.center) + tgt.center
            assert_allclose(p + old.flow, reference, atol=5e-7, rtol=0)
            self.assertFalse(np.allclose(old.flow, result.flow))

    def test_rigid_and_binding_crops_share_axes_by_default(self):
        box = replace(self.box, extent=[3.0, 0.4, 0.4], rotation_xyz=[np.pi / 2, 0, np.pi / 2])
        points = np.array([[0, 0, 1], [0, 1, 0]])
        vertices = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        args = points, box, vertices, vertices + [0.5, 0, 0], self.f
        assert_array_equal(box.contains(points), [True, False])
        assert_array_equal(box.contains(points, for_binding=True), [True, False])
        default = MeshUpdate.from_box(*args)
        legacy = MeshUpdate.from_box(*args, legacy_box_rotation=True)
        assert_array_equal(default.source_indices, [0])
        assert_array_equal(legacy.source_indices, [1])
        pair = points, self.src, self.tgt, {"x": box}, {"x": box}
        assert_array_equal(compute_scene_flow_pair(*pair, {"x": default}).layer, [3, 1])
        old = compute_scene_flow_pair(*pair, {"x": legacy}, legacy_box_rotation=True)
        assert_array_equal(old.layer, [2, 3])
