# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from meshbind.__main__ import _demo, main


class CliTests(unittest.TestCase):
    def test_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            source, target = Path(temp) / "pair.npz", Path(temp) / "flow.npz"
            np.savez(source, **_demo())
            args = ["--input", str(source), "--output", str(target)]
            main(args)
            with np.load(target, allow_pickle=False) as result:
                assert_array_equal(result["layer"], [3, 2, 1])
                assert_allclose(result["flow"][0], [0, -0.4, 0.2])
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(args)

    def test_partial_mesh_reports_error(self):
        with tempfile.TemporaryDirectory() as temp:
            source, target = Path(temp) / "pair.npz", Path(temp) / "flow.npz"
            fields = _demo()
            del fields["mesh/0/faces"]
            np.savez(source, **fields)
            error = io.StringIO()
            with self.assertRaises(SystemExit), redirect_stderr(error):
                main(["--input", str(source), "--output", str(target)])
            self.assertIn("mesh/0 requires", error.getvalue())
            self.assertFalse(target.exists())

    def test_legacy_rotation_and_explicit_class_selection(self):
        fields = _demo()
        fields["categories"] = np.array(["RoadWorker"])
        fields["points"] = np.array([[0, 0, 1], [0, 1, 0]])
        box = np.array([[0, 0, 0, 3.0, 0.4, 0.4, np.pi / 2, 0, np.pi / 2]])
        fields["source_boxes"] = fields["target_boxes"] = box
        fields["mesh/0/source"] = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]])
        fields["mesh/0/target"] = fields["mesh/0/source"] + [0.5, 0, 0]
        cases = [
            ([], [3, 1]),
            (["--legacy-box-rotation"], [2, 3]),
            (
                ["--legacy-box-rotation", "--human-type", "Pedestrian", "--human-type", "Child"],
                [2, 1],
            ),
        ]
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            source = Path(temp) / "pair.npz"
            np.savez(source, **fields)
            for i, (args, expected) in enumerate(cases):
                target = Path(temp) / f"flow-{i}.npz"
                main(["--input", str(source), "--output", str(target), *args])
                with np.load(target, allow_pickle=False) as result:
                    assert_array_equal(result["layer"], expected)
