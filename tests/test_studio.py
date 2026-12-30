# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Round trips for the standalone object-flow endpoint, using synthetic data."""

from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from meshbind.studio import compute_object, create_server, read_faces


FACES = [[0, 1, 2]]


def example():
    return {
        "obj_type": "Pedestrian",
        "src_xyz": [[4, 4, 4], [.5, .2, .02], [.2, .4, 0]],
        "src_mesh_vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        "tgt_mesh_vertices": [[1, 0, 0], [2, 0, 0], [1, 1, 0]],
        "bind_max_dist_m": .25,
    }


class ObjectFlowTest(unittest.TestCase):
    def test_keeps_object_local_indices_for_fallback(self):
        result = compute_object(example(), FACES)
        self.assertEqual(result["unbound_policy"], "keep_existing")
        self.assertEqual(result["bound_rows"], [1, 2])
        self.assertEqual(result["n_bound"], 2)
        self.assertAlmostEqual(result["bind_ratio"], 2 / 3)
        self.assertAlmostEqual(result["mean_bind_dist_m"], .01)
        np.testing.assert_allclose(result["flow"], [[0, 0, 0], [1, 0, 0], [1, 0, 0]], atol=1e-6)

    def test_triangle_deformation(self):
        payload = example()
        payload["tgt_mesh_vertices"] = [[0, 0, 0], [2, 0, 0], [0, 1, 0]]
        result = compute_object(payload, FACES)
        np.testing.assert_allclose(result["flow"][1:], [[.5, 0, 0], [.2, 0, 0]], atol=1e-6)

    def test_collapsed_mesh_retains_all_previous_vectors(self):
        for field in ("src_mesh_vertices", "tgt_mesh_vertices"):
            value = compute_object({**example(), field: [[0, 0, 0]] * 3}, FACES)
            self.assertEqual(value["bound_rows"], [])
            self.assertIsNone(value["mean_bind_dist_m"])
            json.dumps(value, allow_nan=False)

    def test_bad_object_never_returns_an_update(self):
        for change in ({"obj_type": "Car"}, {"extra": 0}, {"bind_max_dist_m": True},
                       {"bind_max_dist_m": 0}, {"bind_max_dist_m": float("nan")},
                       {"src_xyz": []}, {"src_xyz": [[1, 2, False]]},
                       {"src_xyz": [[1, float("inf"), 3]]},
                       {"tgt_mesh_vertices": [[0, 1, 2]]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compute_object({**example(), **change}, FACES)
        with self.assertRaises(ValueError):
            compute_object(example(), [[0, 1, 3]])

    def test_topology_uses_integer_triples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "faces.json"
            for faces in ([], [[1, 2]], [[0, 1, True]], [[0, 1, -1]], [[0, 1, .5]]):
                path.write_text(json.dumps(faces), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_faces(path)

    def test_local_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "faces.json"
            path.write_text(json.dumps(FACES), encoding="utf-8")
            with create_server(path, port=0) as server:
                self.assertEqual(server.server_address[0], "127.0.0.1")
                thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .05})
                thread.start()
                try:
                    def post(route="/sceneflow/object", body=None, headers=None):
                        conn = HTTPConnection(*server.server_address, timeout=5)
                        try:
                            conn.request("POST", route, json.dumps(example()) if body is None else body,
                                         {"Content-Type": "application/json", **(headers or {})})
                            response = conn.getresponse()
                            return response.status, json.loads(response.read())
                        finally:
                            conn.close()

                    status, result = post()
                    self.assertEqual(status, 200)
                    self.assertEqual(result["bound_rows"], [1, 2])
                    self.assertEqual(post("/unavailable")[0], 404)
                    self.assertEqual(post(body="{}")[0], 400)
                    self.assertEqual(post(body="{")[0], 400)
                    self.assertEqual(post(headers={"Content-Type": "text/plain"})[0], 415)
                    self.assertEqual(post(headers={"Origin": "null"})[0], 403)
                    self.assertEqual(post(headers={"Host": "example.invalid"})[0], 403)
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
