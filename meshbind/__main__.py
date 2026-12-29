# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Run one frame pair from numeric arrays, or inspect a synthetic example."""

import argparse
from pathlib import Path

import numpy as np

from .flow import DEFAULT_HUMAN_TYPES, Box, MeshUpdate, compute_scene_flow_pair


def _demo():
    pose = np.eye(4)
    pose[0, 3] = 1.0
    return {
        "points": np.array([[0.2, 0.3, 0.1], [0.2, 0.3, 0.4], [4, 2, 1]]),
        "source_pose": np.eye(4),
        "target_pose": pose,
        "categories": np.array(["Pedestrian"]),
        "source_boxes": np.array([[0, 0, 0, 2, 2, 2, 0, 0, 0]]),
        "target_boxes": np.array([[0.5, 0, 0, 2, 2, 2, 0, 0, 0]]),
        "mesh/0/source": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        "mesh/0/target": np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]]),
        "mesh/0/faces": np.array([[0, 1, 2]]),
    }


def _compute(data, human_types, max_dist, candidates, legacy_box_rotation=False):
    src, tgt, updates = {}, {}, {}
    points = data["points"]
    categories = data["categories"]
    if categories.ndim != 1 or categories.dtype.kind != "U":
        raise ValueError("categories must be a 1D Unicode array")
    for name, destination in (("source_boxes", src), ("target_boxes", tgt)):
        boxes = data[name]
        if boxes.shape != (len(categories), 9):
            raise ValueError(f"{name} must contain one row of nine values per category")
        for i, row in enumerate(boxes):
            destination[str(i)] = Box(categories[i], row[:3], row[3:6], row[6:])
    for key, box in src.items():
        fields = [f"mesh/{key}/{field}" for field in ("source", "target", "faces")]
        if not any(field in data for field in fields):
            continue
        if not all(field in data for field in fields):
            raise ValueError(f"mesh/{key} requires source, target and faces")
        if box.category in human_types:
            updates[key] = MeshUpdate.from_box(
                points,
                box,
                *(data[field] for field in fields),
                max_face_candidates=candidates,
                max_bind_dist_m=max_dist,
                legacy_box_rotation=legacy_box_rotation,
            )
    return compute_scene_flow_pair(
        points,
        data["source_pose"],
        data["target_pose"],
        src,
        tgt,
        updates,
        human_types=human_types,
        legacy_box_rotation=legacy_box_rotation,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m meshbind", description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="frame-pair NPZ with aligned meshes")
    source.add_argument("--demo", action="store_true", help="use three synthetic returns")
    parser.add_argument("--output", type=Path, help="new NPZ for flow and layer arrays")
    parser.add_argument("--max-bind-dist-m", type=float, default=0.25)
    parser.add_argument("--max-face-candidates", type=int, default=16)
    parser.add_argument(
        "--human-type",
        action="append",
        help="replace the eight annotation categories, repeat for each eligible category",
    )
    parser.add_argument(
        "--legacy-box-rotation",
        action="store_true",
        help="use the earlier Euler difference update and fixed-axis mesh crop",
    )
    args = parser.parse_args(argv)
    if args.input and not args.output:
        parser.error("--input requires --output")
    if (
        not np.isfinite(args.max_bind_dist_m)
        or args.max_bind_dist_m < 0
        or args.max_face_candidates < 1
    ):
        parser.error("provide a finite nonnegative distance and at least one candidate")
    settings = (
        args.human_type or DEFAULT_HUMAN_TYPES,
        args.max_bind_dist_m,
        args.max_face_candidates,
        args.legacy_box_rotation,
    )
    try:
        if args.demo:
            result = _compute(_demo(), *settings)
        else:
            with np.load(args.input, allow_pickle=False) as data:
                result = _compute(data, *settings)
        if args.output:
            with args.output.open("xb") as stream:
                np.savez_compressed(stream, flow=result.flow, layer=result.layer)
    except (KeyError, OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    counts = np.bincount(result.layer, minlength=4)
    print(f"ego={counts[1]} box={counts[2]} mesh={counts[3]}")
    if args.demo:
        print("flow (m)")
        print(result.flow)


if __name__ == "__main__":
    main()
