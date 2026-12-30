# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""CPU object-flow endpoint for a local SF-Studio editor.

Run as a separate process with a triangle table matching both posed meshes.
The service does not load scenes, store annotations or access the network
beyond the loopback listener.
"""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from ._arrays import topology
from .binding import bind_points_to_mesh_once, recover_points_from_binding


HUMAN_TYPES = {"Pedestrian", "Child", "BicycleRider", "MotorcycleRider", "ScooterRider"}
FIELDS = {"obj_type", "src_xyz", "src_mesh_vertices", "tgt_mesh_vertices", "bind_max_dist_m"}
MAX_BYTES = 64 * 1024 * 1024
MAX_POINTS = 200_000
MAX_VERTICES = 250_000


def _vectors(rows, limit):
    if not isinstance(rows, list) or not 0 < len(rows) <= limit:
        raise ValueError("expected a nonempty vector array within the object size limit")
    if not all(isinstance(row, list) and len(row) == 3 and
               all(type(v) in (int, float) for v in row) for row in rows):
        raise ValueError("expected numeric xyz triples")
    vectors = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(vectors).all() or np.max(np.abs(vectors)) > 1e6:
        raise ValueError("expected finite local coordinates in metres")
    return vectors


def read_faces(path):
    """Read the same zero-based triangle list used for rendering in the editor."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("topology exceeds size limit")
    faces = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(faces, list) or not faces or not all(
        isinstance(face, list) and len(face) == 3 and all(type(v) is int for v in face)
        for face in faces
    ):
        raise ValueError("expected an array of integer index triples")
    return topology(faces, MAX_VERTICES)


def compute_object(payload, faces):
    """Compute only accepted rows. Callers keep the original flow elsewhere."""
    start = perf_counter()
    if not isinstance(payload, dict) or set(payload) != FIELDS:
        raise ValueError("expected the five object fields")
    category = payload["obj_type"]
    if not isinstance(category, str) or category not in HUMAN_TYPES:
        raise ValueError("unsupported mesh category")
    gate = payload["bind_max_dist_m"]
    if type(gate) not in (float, int) or not 0 < gate <= 1e6:
        raise ValueError("binding distance must be positive and finite")
    points = _vectors(payload["src_xyz"], MAX_POINTS)
    source = _vectors(payload["src_mesh_vertices"], MAX_VERTICES)
    target = _vectors(payload["tgt_mesh_vertices"], MAX_VERTICES)
    if target.shape != source.shape or len(faces) == 0:
        raise ValueError("both meshes need the same nonempty topology")

    binding = bind_points_to_mesh_once(points, source, faces, max_bind_dist_m=gate)
    recovered = recover_points_from_binding(binding, target, faces)
    valid = np.isfinite(recovered).all(axis=1)
    rows = binding.point_idx[valid]
    # The five-field protocol has no ego pose, box transform or previous flow.
    # Preserve the source indices. Zeroes in unbound rows are placeholders only.
    flow = np.zeros(points.shape, dtype=np.float32)
    flow[rows] = recovered[valid] - points[rows]
    return {
        "flow": flow.tolist(),
        "bound_rows": rows.tolist(),
        "unbound_policy": "keep_existing",
        "n_bound": len(rows),
        "bind_ratio": len(rows) / len(points),
        "mean_bind_dist_m": float(binding.bind_dist_m[valid].mean()) if len(rows) else None,
        "compute_wall_s": perf_counter() - start,
    }


class _Handler(BaseHTTPRequestHandler):
    timeout = 15
    server_version = "MeshBind"
    sys_version = ""

    def log_message(self, *args):
        # A local service should not retain request paths, headers or scene data.
        pass

    def _reply(self, status, obj):
        data = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        port = self.server.server_port
        if self.path != "/sceneflow/object":
            return self._reply(404, {"error": "unknown route"})
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}") or "Origin" in self.headers:
            return self._reply(403, {"error": "use the local editor server"})
        if self.headers.get_content_type() != "application/json":
            return self._reply(415, {"error": "expected JSON"})
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or "Transfer-Encoding" in self.headers:
            return self._reply(400, {"error": "one content length is required"})
        try:
            length = int(sizes[0])
            if not 0 < length <= MAX_BYTES:
                return self._reply(413, {"error": "invalid object size"})
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("truncated request")
            result = compute_object(json.loads(body), self.server.faces)
        except (ValueError, TypeError, OverflowError, RecursionError, FloatingPointError):
            return self._reply(400, {"error": "check object fields, vertices and triangle indices"})
        except TimeoutError:
            return self._reply(408, {"error": "request timed out"})
        self._reply(200, result)


def create_server(faces_path, port=8091):
    faces = read_faces(faces_path)
    server = HTTPServer(("127.0.0.1", port), _Handler)
    server.faces = faces
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", type=Path, required=True, help="shared triangle JSON used by SF-Studio")
    parser.add_argument("--port", type=int, default=8091, help="loopback port (default 8091)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("choose a port between 1 and 65535")
    try:
        server = create_server(args.faces, args.port)
    except (OSError, ValueError, OverflowError, RecursionError) as exc:
        parser.error(f"cannot start object service: {exc}")
    with server:
        print(f"POST http://127.0.0.1:{server.server_port}/sceneflow/object", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
