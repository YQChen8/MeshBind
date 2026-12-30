# MeshBind

**Point-to-Mesh Binding for Non-Rigid Scene Flow Automatic Annotation**

[Preprint · arXiv 2026](https://arxiv.org/abs/2610.12895) · [PDF](https://arxiv.org/pdf/2610.12895) · [SF-Studio annotation tool](https://github.com/YQChen8/SF-Studio) · [Editor setup](#review-annotations-in-sf-studio) · [Benchmark & video](#suscape-flow-benchmark) · [Quick start](#quick-start) · [BibTeX](https://arxiv.org/bibtex/2610.12895) · [Noncommercial license](#license)

MeshBind follows LiDAR returns as a human mesh bends between frames. Each return keeps a location on a triangle and an offset in that triangle’s local frame. When a limb rotates, both the surface location and the offset move with it.

[![From a camera crop and LiDAR points to a surface binding and three layers of scene flow](media/meshbind-pipeline.jpg)](https://arxiv.org/html/2610.12895v1)

*Figure 2 from the [paper](https://arxiv.org/html/2610.12895v1). The top row follows a return from alignment through mesh recovery. The bottom row shows the three motion layers and their review in SF-Studio.*

This repository implements the geometry in [Sections IV-A to IV-C](https://arxiv.org/html/2610.12895v1#S4) on CPU. Start with camera-space mesh predictions or meshes already aligned to LiDAR. The NumPy/SciPy library covers [alignment](meshbind/alignment.py), [binding](meshbind/binding.py) and [layered flow](meshbind/flow.py). Use the [SF-Studio editor](#review-annotations-in-sf-studio) to inspect and correct a result. The body estimator, trained models, datasets and benchmark service are separate from this geometry package.

## SUScape-Flow Benchmark

A moving car and a walking person can have the same average speed. A single rigid transform can describe the car, but it misses the different directions in which a pedestrian’s hands and feet move. **SUScape-Flow Benchmark (SFB)** measures this difference at the point level.

| From [Section V](https://arxiv.org/html/2610.12895v1#S5) | Coverage |
| --- | --- |
| Capture | 1,059 sequences · 41,196 frames at 2 Hz · 64-beam LiDAR and six synchronized cameras |
| Sequence split | 741 training · 159 validation · 159 test |
| Consecutive frames | 28,080 training pairs · 6,026 test pairs · 0.5 seconds between scans |

**Why report separate errors?** Non-rigid points account for only 0.45% of valid test returns. A single average can hide a large error on a moving limb. Section V-B reports endpoint error for rigid, semi-rigid and non-rigid motion alongside the standard dynamic foreground, static foreground and static background groups.

[![Four pedestrians with projected flow from optical flow, estimators, rigid boxes and MeshBind](media/pedestrian-flow.jpg)](https://arxiv.org/html/2610.12895v1#S5)

*Figure 6 from the paper. Compare the last two columns. A rigid box assigns similar motion across the body. MeshBind follows individual limbs. Hue indicates direction and brightness indicates magnitude.*

### Explore the benchmark interface

[![SUScape-Flow Benchmark video preview with a pedestrian mesh and LiDAR returns](media/benchmark-preview.jpg)](https://yqchen8.github.io/YQChen8/?lang=en#benchmark)

**[Watch the 31-second tour](https://yqchen8.github.io/YQChen8/?lang=en#benchmark)** · [Download MP4](https://raw.githubusercontent.com/YQChen8/MeshBind/main/media/benchmark-tour.mp4) · [Evaluation protocol](https://arxiv.org/html/2610.12895v1#S5.SS2)

The video shows the leaderboard, comparisons across training settings and the scene viewer. Follow a pedestrian in the point cloud, inspect the mesh and compare the projected motion with the camera view. For results, see Tables I and II in the paper. They separate zero-shot evaluation from fine-tuning and training from scratch. The clip is a silent interface walkthrough. The benchmark implementation and submissions are not distributed here.

## Quick start

Use Python 3.10 or newer. Run these commands from the repository root.

```bash
python -m pip install .
python -m meshbind --demo
python -m unittest discover -s tests -v
```

The demo uses three synthetic returns. The first follows a triangle through a quarter turn. The second is too far from the mesh and follows its box. The third is a background return from a moving sensor.

```text
ego=1 box=1 mesh=1
flow (m)
[[ 0.  -0.4  0.2]
 [ 0.5  0.   0. ]
 [-1.   0.   0. ]]
```

## Review annotations in SF-Studio

[**SF-Studio · SUSTechPOINTS editor**](https://github.com/YQChen8/SF-Studio) · [中文指南](https://github.com/YQChen8/SF-Studio/blob/main/README.zh-CN.md) · [Camera calibration](https://github.com/YQChen8/SF-Studio#check-camera-calibration) · [Deployment](https://github.com/YQChen8/SF-Studio/blob/main/doc/deploy_server.md) · [Docker](https://github.com/YQChen8/SF-Studio/blob/main/doc/docker.md) · [Server API](https://github.com/YQChen8/SF-Studio/blob/main/server/README.md#editor-api)

[![A pedestrian mesh and scene-flow vectors in the original SUSTechPOINTS editor, alongside the front camera and orthographic views](https://raw.githubusercontent.com/YQChen8/SF-Studio/c03bcd46703ac1575c42e6d269a3352e1f986325/docs/studio.png)](https://github.com/YQChen8/SF-Studio#run-the-demo)

*The [two-frame demo](https://github.com/YQChen8/SF-Studio/blob/main/examples/create_demo.py) generates the images, point clouds, meshes and poses locally. Use **⋮ → Experimental → Camera-LiDAR calibration** to review projected points and boxes. Double-click the calibration matrix to download the adjusted parameters.*

### Recompute flow after a mesh edit

Follow the [editor quick start](https://github.com/YQChen8/SF-Studio#run-the-demo) in a sibling directory named `SF-Studio`. The editor uses the original React Scripts and CherryPy workflow. It can display existing annotations on its own. To recompute an object's flow, start the [CPU service](meshbind/studio.py) from the MeshBind repository with the same triangle table as the editor.

```bash
python -m meshbind.studio --faces ../SF-Studio/public/models/mhr_faces.json
```

In a second terminal, stop the read-only editor, activate its Python environment and run these commands from `SF-Studio/`. Enable writes only on the demo or a backed-up copy of your data.

```bash
python examples/check_meshbind.py
SAM3DB_API_URL=http://127.0.0.1:8091 python main.py --data-root examples/data --save yes
```

1. Open [frame 000001](http://127.0.0.1:8080/?scene=studio_demo&frame=000001), close **Output** and wait for the next frame to load.
2. Under **⋮**, turn on **Enable scene flow** and select **Scene Flow → Flow display → Arrows**. Select **Pedestrian 1** and enable **source mesh**.
3. Press **M**, drag a translation handle and press **M** three more times to cycle through rotation, scale and exit. After both saves finish, refresh to inspect the new vectors. See [saving and retries](https://github.com/YQChen8/SF-Studio/blob/main/webapp/README.md#use-the-original-controls) if a step fails.

The CPU service accepts `POST /sceneflow/object` on loopback. It uses one object's points, source and target vertices, category and binding distance. Both meshes must share the same face table and vertex order. The service returns object-local `bound_rows` and displacements. The editor preserves existing vectors for rejected points and collapsed faces. For ego motion and box tracks, use the [frame-pair API](#compute-a-frame-pair).

The two programs run separately. The editor retains [its own GPL v3 license](https://github.com/YQChen8/SF-Studio/blob/main/LICENSE). The MeshBind geometry and CPU service follow the [terms below](#license).

## Bind once and recover across frames

Provide positions in metres and a shared triangle list. Vertex IDs must refer to the same body locations across frames. A change to the order or winding of the faces breaks correspondence.

```python
import numpy as np
from meshbind import bind_points_to_mesh_once, recover_points_from_binding

points = np.array([[0.2, 0.3, 0.1], [0.2, 0.3, 0.4]])
source = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
target = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]])
faces = np.array([[0, 1, 2]])

binding = bind_points_to_mesh_once(points, source, faces)
predicted = recover_points_from_binding(binding, target, faces)
flow = predicted - points[binding.point_idx]

np.testing.assert_array_equal(binding.point_idx, [0])
np.testing.assert_allclose(flow, [[0.0, -0.4, 0.2]])
```

[Section IV-B](https://arxiv.org/html/2610.12895v1#S4.SS2) describes the anchor and residual. For each source point, the implementation queries up to 16 nearby face centroids. It projects onto each triangle interior or its nearest edge or vertex, then chooses the nearest projection among those candidates. This vectorized calculation covers all seven triangle regions. The shortlist may miss a long triangle whose centroid is far away. Set `max_face_candidates=len(faces)` for exhaustive search on small meshes.

The binding records `face_idx`, `bary`, `residual_local_t1t2n`, `bind_dist_m` and the retained point rows. The residual uses the first edge tangent, the second tangent and the face normal. Recovery interpolates the target triangle with the stored barycentric weights and rotates the residual into target coordinates. `binding.weights()` returns optional reliability weights with a default decay of 10 per metre. They do not change the replacement rule.

- Points farther than `max_bind_dist_m=0.25` are excluded from the binding.
- Source triangles with cross-product norm below `1e-6` are excluded before building the search tree.
- A collapsed target triangle gives a NaN row in standalone recovery. The frame-pair function keeps the earlier box or ego estimate for that return.

## Compute a frame pair

Use matched track IDs for boxes and meshes. The source and target poses are 4 × 4 LiDAR-to-world transforms. Each box and mesh uses the LiDAR frame at its own timestamp.

```python
import numpy as np
from meshbind import Box, MeshUpdate, compute_scene_flow_pair

points = np.array([[0.2, 0.3, 0.1], [0.2, 0.3, 0.4], [4, 2, 1]])
vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
next_vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]])
faces = np.array([[0, 1, 2]])
box = Box("Pedestrian", [0, 0, 0], [2, 2, 2], [0, 0, 0])
next_box = Box("Pedestrian", [0.5, 0, 0], [2, 2, 2], [0, 0, 0])
update = MeshUpdate.from_box(points, box, vertices, next_vertices, faces)
pose = np.eye(4)
next_pose = np.eye(4)
next_pose[0, 3] = 1

result = compute_scene_flow_pair(
    points, pose, next_pose,
    source_boxes={"track": box}, target_boxes={"track": next_box},
    meshes={"track": update},
)
np.testing.assert_array_equal(result.layer, [3, 2, 1])
```

The three layers in [Algorithm 1](https://arxiv.org/html/2610.12895v1#S4) replace earlier positions for affected points. The result contains `flow` as a float32 array of shape `(N, 3)` in source order, and `layer` as a uint8 array of shape `(N,)`. Displacements are target LiDAR positions minus source LiDAR positions. A static background can have nonzero flow as the sensor moves.

| Layer | Position estimate | Applies to |
| --- | --- | --- |
| 1 | Source LiDAR → world → target LiDAR | All returns initially |
| 2 | Rigid motion about the matched box centres | Points inside a matched source box |
| 3 | Transport through corresponding mesh triangles | Accepted returns on eligible tracks |

`MeshUpdate.from_box` keeps exact source indices, including duplicate returns. If you construct a `MeshUpdate` with only a binding, target vertices and target faces, the function matches the stored points against the source cloud within `bind_replace_max_dist_m=0.05`. Among multiple matches to one row within a track, the closest wins. In overlapping tracks the last update within a layer wins.

## Command-line input

Run `python -m meshbind --input pair.npz --output flow.npz`. The input is an unpickled NumPy archive with matched boxes in the same row order. The output must be a new file. It contains `flow` and `layer`.

| Input key | Shape | Meaning |
| --- | --- | --- |
| `points` | `(N, 3)` | Source LiDAR coordinates |
| `source_pose`, `target_pose` | `(4, 4)` each | LiDAR-to-world transforms |
| `categories` | `(B,)` | NumPy Unicode array of object categories |
| `source_boxes`, `target_boxes` | `(B, 9)` each | Centre xyz, full side lengths xyz, Euler angles xyz in radians |
| `mesh/i/source`, `mesh/i/target` | `(V, 3)` each | Optional pair of aligned vertex arrays for box row `i`, starting at 0 |
| `mesh/i/faces` | `(F, 3)` | Shared zero-based integer triangles for that row |

Supply all three mesh arrays for a row or omit all three. The CLI accepts `--max-face-candidates`, `--max-bind-dist-m` and repeated `--human-type` options. With matching meshes, the default categories follow Section V-A. They are `Pedestrian`, `Child`, `BabyCart`, `BicycleRider`, `ScooterRider`, `MotorcycleRider`, `BicycleGroup` and `RoadWorker`. These eight categories control annotation eligibility. Section V-B groups points separately for evaluation. To restrict refinement, pass one flag per category, for example `--human-type Pedestrian --human-type Child`.

## Align camera predictions

[Alignment utilities](meshbind/alignment.py) implement the geometric part of [Section IV-A](https://arxiv.org/html/2610.12895v1#S4.SS1). Supply already reconstructed vertices and keypoints in camera coordinates, including the predicted camera translation.

1. Create a `ViewPrediction` per detection. Pass the clipped 2D box area in pixels squared. `select_views(predictions)` keeps the largest positive-area detection for each track.
2. Call `search_alignment(selected.values(), lidar_xyz)` once on a representative scene sample. It scores both extrinsic directions, six axis permutations and eight sign choices by mean keypoint-to-cloud distance. The default uses all input points.
3. Reuse the returned alignment with `align_view(view, alignment, box_center)` across the scene. By default the mean of the mesh vertices is translated to the box centre. Omit `box_center` to skip this step.

## Conventions and verification

By default, both box crops use intrinsic XYZ rotations. Given a source row vector `p` and box centres `c0` and `c1`, the rigid estimate is `(p - c0) @ R0 @ R1.T + c1`. This composes the two orientations even when roll, pitch and yaw change together.

<details>
<summary>Reproduce the original processing scripts’ parameter choices</summary>

- For the alignment helpers, use `min_area_px2=25.0` in `select_views`, `max_points=150_000, seed=0` in `search_alignment` and `anchor="bbox_center"` in `align_view`.
- For the frame-pair CLI, use `--legacy-box-rotation --human-type Pedestrian --human-type Child`. The historical scripts crop mesh points with fixed-axis xyz and subtract Euler angles component by component for the rigid transform.
- In Python, pass `legacy_box_rotation=True` to both `MeshUpdate.from_box` and `compute_scene_flow_pair`. Set `human_types=("Pedestrian", "Child")` on the latter.

</details>

Check the convention before using boxes from a different sensor system.

The implementation uses float64 geometry internally. Synthetic tests cover rigid invariance, deformation across adjacent faces, degenerate geometry, alignment, layer priority and NPZ round trips. They check geometric behavior only. This package does not reproduce dataset-level accuracy or training results.

## Citation

For the complete author list and publication metadata, use the [arXiv record](https://arxiv.org/abs/2610.12895) or [download the BibTeX entry](https://arxiv.org/bibtex/2610.12895).

## License

The original [MeshBind geometry library, CLI and local service](meshbind/), [tests](tests/) and packaging configuration are available under the [PolyForm Noncommercial License 1.0.0](LICENSE) (`PolyForm-Noncommercial-1.0.0`).

- **Research and reuse.** Noncommercial use, modification and redistribution are permitted under the [full terms](https://polyformproject.org/licenses/noncommercial/1.0.0). The license also specifies permitted uses by educational institutions, public research organizations and other listed organizations regardless of funding source. Include the license or its URL and any required notices with redistributed copies.
- **Commercial licensing.** For commercial integration or other uses outside those terms, [request separate written permission](https://github.com/YQChen8/MeshBind/issues/new?template=commercial.yml) from the rights holders before use. Issues are public. Provide only a brief, nonconfidential summary. Opening an issue does not grant permission.
- **Other materials.** The code license excludes the paper, figures, [demo video](media/), datasets and third-party works. Those materials remain subject to their own terms. This repository does not distribute the benchmark implementation.
