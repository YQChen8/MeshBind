# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from meshbind import ViewPrediction, align_view, search_alignment, select_views


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler("xyz", [0.7, -0.1, 0.4]).as_matrix()
        t[:3, 3] = [1.8, 2.3, -0.5]
        p = np.array([[0.2, 0.3, 1.1], [0.5, -0.1, 1.4], [0.8, 0.7, 1.8]])
        self.view = ViewPrediction("a", "front", 49, p, p, t)

    def test_largest_valid_box_per_track(self):
        small = replace(self.view, object_id="b", area_px2=24.99)
        large = replace(self.view, view="side", area_px2=56)
        tie = replace(large, view="other")
        invalid = replace(self.view, object_id="c", area_px2=0.0)
        views = [self.view, small, large, tie, invalid]
        selected = select_views(views)
        self.assertEqual(list(selected), ["a", "b"])
        self.assertIs(selected["a"], large)
        self.assertEqual(list(select_views(views, min_area_px2=25)), ["a"])

    def test_signed_permutation_both_extrinsic_directions(self):
        corrected = self.view.keypoints_cam[:, [2, 0, 1]] * [1, -1, -1]
        for invert in (False, True):
            t = self.view.extrinsic
            t = np.linalg.inv(t) if invert else t
            lidar = corrected @ t[:3, :3].T + t[:3, 3]
            fit = search_alignment([self.view], lidar)
            self.assertEqual(fit.lidar_to_camera, invert)
            self.assertEqual(fit.permutation, (2, 0, 1))
            self.assertEqual(fit.signs, (1, -1, -1))
            self.assertLess(fit.mean_distance_m, 1e-12)
            assert_allclose(align_view(self.view, fit)[0], lidar)
            vertices, joints = align_view(self.view, fit, [1, 2, 3])
            assert_allclose(vertices.mean(axis=0), [1, 2, 3])
            assert_allclose(joints, vertices)
            vertices, joints = align_view(self.view, fit, [1, 2, 3], anchor="bbox_center")
            assert_allclose((vertices.min(axis=0) + vertices.max(axis=0)) / 2, [1, 2, 3])
            self.assertFalse(np.allclose(vertices.mean(axis=0), [1, 2, 3]))

    def test_full_cloud_and_reproducible_explicit_sampling(self):
        t = self.view.extrinsic
        points = self.view.keypoints_cam @ t[:3, :3].T + t[:3, 3]
        full = search_alignment([self.view], points)
        self.assertLess(full.mean_distance_m, 1e-12)
        sample = search_alignment([self.view], points, max_points=1, seed=0)
        self.assertGreater(sample.mean_distance_m, 0.1)
        row = np.random.default_rng(0).choice(len(points), 1, replace=False)
        self.assertEqual(sample, search_alignment([self.view], points[row]))
        with self.assertRaises(ValueError):
            search_alignment([self.view], points, max_points=0)

    def test_invalid_scene_and_pose(self):
        with self.assertRaises(ValueError):
            search_alignment([], [[0, 0, 0]])
        with self.assertRaises(ValueError):
            search_alignment([self.view], np.empty((0, 3)))
        with self.assertRaises(ValueError):
            search_alignment([replace(self.view, extrinsic=np.zeros((4, 4)))], [[0, 0, 0]])
