# Visualization module — what came from mamma

This document records the parts of `src/visualization/` that were derived
from `/home/g1jruiz/mamma/visualization/rerun_log.py`. Everything listed here
was adapted (not copied verbatim) to fit mv-hmr's tensor layout and API, but
the core logic is theirs.

---

## `helpers.py` — `vertex_normals()`

**Source:** `mamma/visualization/rerun_log.py`, function `_vertex_normals()` (lines 44–62).

**What it does:** Computes per-vertex smooth normals by scatter-summing
unnormalized face cross-products (magnitude = 2 × area) into vertex slots,
then normalizing. This is the standard area-weighted smooth normal recipe,
implemented without trimesh for speed (~5–10× faster).

**Changes made:** Renamed to `vertex_normals` (public), added type hints,
added docstring. No logic changes.

---

## `helpers.py` — `orthonormalize()`

**Source:** `mamma/visualization/rerun_log.py`, function `_orthonormalize()` (lines 65–76).

**What it does:** Snaps a near-rotation matrix to the closest proper
orthonormal matrix via SVD, correcting floating-point drift in dataset
extrinsics that would otherwise cause the rerun viewer to reject the transform.

**Changes made:** Renamed to `orthonormalize` (public), added type hints.
No logic changes.

---

## `logger.py` — `log_ground()`

**Source:** `mamma/visualization/rerun_log.py`, method `RerunSceneLogger.log_ground()` (lines 202–222).

**What it does:** Logs a gray quad mesh at floor height as a static rerun
entity. The quad is built from 4 corner vertices in the plane perpendicular
to `up_axis`, split into 2 triangles.

**Changes made:** Ported from mamma's `Camera`-aware class method to a
standalone method on `RerunLogger`. `floor_height` parameter replaces
mamma's positional argument. Static flag added (`static=True`) for rerun 0.30.x.

---

## `logger.py` — `log_mesh()` full-archetype-per-frame pattern

**Source:** `mamma/visualization/rerun_log.py`, method `RerunSceneLogger.log_meshes()` (lines 226–300), specifically the design decision in its docstring.

**What it does:** Logs the full `Mesh3D` archetype (vertex positions, normals,
triangle indices, albedo) on every frame rather than logging topology once as
static and only updating positions per frame.

**Why (from mamma's docstring):** "an earlier optimization logged
triangle_indices + albedo + frame-0 vertex_positions as static and per-frame
logs as a partial update (positions + normals only). In practice rerun's viewer
rendered the static frame-0 positions even when the temporal log shipped fresh
positions." The full-archetype-per-frame approach costs ~21 KB/frame extra in
the .rrd but avoids the bug entirely.

**Changes made:** mv-hmr's version is a per-frame method call (not a batched
loop over all frames). Threading is omitted since the bottleneck in mv-hmr is
GPU→CPU transfer (done once in `set_gt_vertices`), not normal computation.

---

## `scene.py` — `_compute_floor_height()`

**Source:** `mamma/visualization/rerun_log.py`, function `compute_floor_height()` (lines 79–92).

**What it does:** Computes a robust floor height estimate as the 5th percentile
of per-frame minimum vertex Z values across all people. The percentile approach
is resistant to occasional feet-off-ground or noise frames.

**Changes made:** Adapted from mamma's `PersonMotion`-based API to mv-hmr's
`(P, L, V, 3)` numpy arrays. Aggregates across both gt and pred vertex sets
when both are registered.

---

## What was NOT taken from mamma

- **Timeline management (`set_time`):** Implemented independently using rerun
  0.30.x API (`rr.set_time("frame_idx", sequence=...)`,
  `rr.set_time("time", duration=...)`). Mamma's version had a compatibility
  shim for older SDK versions; we target 0.30.x only.

- **Camera logging (`log_camera`):** The world-to-cam → cam-to-world
  conversion (`R_wc = R_cw.T`, `t_wc = -R_wc @ t_cw`) is standard
  linear algebra, not mamma-specific. The entity path convention
  (`world/cameras/<idx>`) follows the same scheme as mamma but uses integer
  indices instead of camera name strings.

- **Image logging:** Independently implemented using `cv2.imencode` +
  `rr.EncodedImage`. Mamma uses a more complex sequential-decode approach for
  video files; mv-hmr reads image files directly.

- **2D keypoint overlay:** Independently designed. Mamma's version includes
  uncertainty tinting via log-variance; mv-hmr's is simpler (visibility mask
  only).

- **`MVHMRScene` orchestrator:** Entirely new. Mamma's equivalent
  (`pipeline.py`) loads data from NPZ files and video paths; mv-hmr receives
  tensors directly from the dataset and SMPL-X forward pass.
