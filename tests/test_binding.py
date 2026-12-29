# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from meshbind import bind_points_to_mesh_once, recover_points_from_binding


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
        self.f = np.array([[0, 1, 2]])

    def test_all_seven_triangle_regions(self):
        points = np.array(
            [
                [0.2, 0.3, 0.1],
                [0.5, -0.1, 0],
                [-0.1, 0.25, 0],
                [0.6, 0.6, 0],
                [-0.1, -0.1, 0],
                [1.1, -0.1, 0],
                [-0.1, 1.1, 0],
            ]
        )
        b = bind_points_to_mesh_once(points, self.v, self.f)
        assert_allclose(
            b.bary,
            [
                [0.5, 0.2, 0.3],
                [0.5, 0.5, 0],
                [0.75, 0, 0.25],
                [0, 0.5, 0.5],
                [1, 0, 0],
                [0, 1, 0],
                [0, 0, 1],
            ],
            atol=1e-14,
        )
        assert_allclose(recover_points_from_binding(b, self.v), points, atol=1e-14)

    def test_inclusive_cutoff_and_weights(self):
        points = [[0.1, 0.1, 0.251], [0.1, 0.1, 0.25], [0.1, 0.1, 0]]
        b = bind_points_to_mesh_once(points, self.v, self.f)
        assert_array_equal(b.point_idx, [1, 2])
        assert_allclose(b.weights(), [np.exp(-2.5), 1.0])

    def test_rigid_motion_transports_off_surface_offsets(self):
        rng = np.random.default_rng(7)
        p = rng.uniform(-0.1, 0.6, (170, 3))
        a = bind_points_to_mesh_once(p, self.v, self.f)
        for _ in range(5):
            r = Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            shift = rng.normal(size=3)
            target = self.v @ r.T + shift
            b = bind_points_to_mesh_once(p @ r.T + shift, target, self.f)
            assert_array_equal(a.point_idx, b.point_idx)
            assert_allclose(a.residual_local_t1t2n, b.residual_local_t1t2n, atol=1e-13)
            assert_allclose(recover_points_from_binding(a, target), b.point_xyz, atol=1e-13)

    def test_neighboring_faces_move_independently(self):
        v = np.vstack((self.v, [0, -1, 0]))
        f = np.array([[0, 1, 2], [0, 3, 1]])
        p = [[0.2, 0.4, 0.1], [0.2, -0.4, 0.1]]
        b = bind_points_to_mesh_once(p, v, f)
        assert_array_equal(b.face_idx, [0, 1])
        v[2] = [0, 0, 2]
        out = recover_points_from_binding(b, v, f)
        assert_allclose(out, [[0.2, -0.1, 0.8], p[1]])

    def test_shortlist_is_not_an_exhaustive_surface_search(self):
        vertices = np.array(
            [
                [0, 0, 0],
                [10, 0, 0],
                [0, 10, 0],
                [0, 0, 0.2],
                [1, 0, 0.2],
                [0, 1, 0.2],
            ]
        )
        faces = [[0, 1, 2], [3, 4, 5]]
        args = [[0.1, 0.1, 0]], vertices, faces
        assert_array_equal(bind_points_to_mesh_once(*args, max_face_candidates=1).face_idx, [1])
        assert_array_equal(bind_points_to_mesh_once(*args, max_face_candidates=2).face_idx, [0])

    def test_degenerate_source_faces_never_consume_a_candidate(self):
        v = np.vstack((self.v, [0, 1e-7, 0]))
        b = bind_points_to_mesh_once(
            [[0.25, 0, 0.1]], v, [[0, 1, 3], [0, 1, 2]], max_face_candidates=1
        )
        assert_array_equal(b.face_idx, [1])

    def test_empty_inputs_and_degeneracy_keep_array_shapes(self):
        empty = np.empty((0, 3))
        for points, faces in [(empty, self.f), (self.v, empty.astype(int)), (self.v, [[0, 1, 1]])]:
            b = bind_points_to_mesh_once(points, self.v, faces)
            self.assertEqual(b.bary.shape, (0, 3))
            self.assertEqual(recover_points_from_binding(b, self.v).shape, (0, 3))

    def test_topology_and_input_checks(self):
        b = bind_points_to_mesh_once(self.v, self.v, self.f)
        with self.assertRaises(ValueError):
            recover_points_from_binding(b, self.v, [[0, 2, 1]])
        with self.assertRaises(ValueError):
            recover_points_from_binding(b, self.v[:2])
        for faces in ([[0, 1, -1]], [[0, 1, 3]], [[0.0, 1.0, 2.0]]):
            with self.assertRaises(ValueError):
                bind_points_to_mesh_once(self.v, self.v, faces)
        with self.assertRaises(ValueError):
            bind_points_to_mesh_once([[0, 1, np.nan]], self.v, self.f)
        for options in ({"max_face_candidates": 0}, {"max_bind_dist_m": -0.1}):
            with self.assertRaises(ValueError):
                bind_points_to_mesh_once(self.v, self.v, self.f, **options)
