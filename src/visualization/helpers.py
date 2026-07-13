"""Pure utility functions — no rerun or project imports."""
from __future__ import annotations

import numpy as np
import torch


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted per-vertex smooth normals.

    Each face's unnormalized cross-product (magnitude = 2 * area) is
    scatter-summed into vertex slots, then the result is normalized.
    This is ~5-10x faster than trimesh and produces identical results.

    Args:
        vertices: (V, 3) float32
        faces:    (F, 3) int

    Returns:
        normals: (V, 3) float32, unit-length
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)  # (F, 3), magnitude = 2 * area
    vn = np.zeros_like(vertices, dtype=np.float32)
    np.add.at(vn, faces[:, 0], face_normals)
    np.add.at(vn, faces[:, 1], face_normals)
    np.add.at(vn, faces[:, 2], face_normals)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-12)


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """Snap a near-rotation matrix to the nearest proper orthonormal via SVD.

    Extrinsics loaded from datasets can drift; this prevents rerun viewer
    rejections without meaningfully changing the camera pose.
    """
    U, _, Vt = np.linalg.svd(R)
    R_fixed = U @ Vt
    if np.linalg.det(R_fixed) < 0:
        U[:, -1] *= -1.0
        R_fixed = U @ Vt
    return R_fixed


def set_time(frame_id: int, fps: float) -> None:
    """Set both rerun timelines for a frame.

    Sets:
        "frame_idx" — integer sequence counter
        "time"      — wall-clock seconds at the given fps
    """
    import rerun as rr

    rr.set_time("frame_idx", sequence=frame_id)
    rr.set_time("time", duration=frame_id / fps)


def unpack_cameras(
    intrinsics: torch.Tensor,
    extrinsics: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (C,3,3) K and (C,3,4) E as float64 numpy arrays.

    Accepts tensors of shape (C,3,3)/(C,3,4) or the expanded
    (P,L,C,3,3)/(P,L,C,3,4) form that datasets store. In the latter
    case the [0,0] slice is taken (cameras are constant across people
    and frames).

    Args:
        intrinsics: camera intrinsics tensor
        extrinsics: camera extrinsics tensor (world-to-cam, 3 rows only)

    Returns:
        K: (C, 3, 3) float64 numpy array
        E: (C, 3, 4) float64 numpy array
    """
    if intrinsics.ndim > 3:
        intrinsics = intrinsics[0, 0]
    if extrinsics.ndim > 3:
        extrinsics = extrinsics[0, 0]
    K = intrinsics.cpu().to(torch.float64).numpy()
    E = extrinsics.cpu().to(torch.float64).numpy()
    return K, E
