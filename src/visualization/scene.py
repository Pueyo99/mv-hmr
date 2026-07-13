"""MVHMRScene — high-level orchestrator for mv-hmr visualization.

Accepts native mv-hmr tensor formats (P, L, C, ...) and drives RerunLogger.
Callers register data via set_* methods, then call run() to execute the
frame loop.

Typical usage:
    scene = MVHMRScene(app_id="h4d_gt", mode="serve")
    scene.set_cameras(sequence.intrinsics, sequence.extrinsics, img_height=2160, img_width=3840)
    scene.set_faces(smpl_faces)
    scene.set_gt_vertices(gt_vertices)   # (P, L, V, 3) from smplx_w_to_verts()
    scene.set_pred_vertices(pred_vertices)
    scene.run(fps=25.0, img_dirs=sequence.img_dirs)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch

from src.utils.colors import PastelColors

from .helpers import unpack_cameras
from .logger import OutputMode, RerunLogger


class MVHMRScene:
    """Translate mv-hmr tensors into RerunLogger calls.

    Args:
        app_id:    Recording identifier shown in the rerun viewer.
        mode:      Output mode — see RerunLogger for details.
        save_path: Required when mode="save".
        grpc_port: gRPC port (mode="serve" only).
        web_port:  Web viewer port (mode="serve" only).
        colors:    List of (R, G, B) tuples for per-person coloring.
                   Defaults to PastelColors.COLORS.
    """

    def __init__(
        self,
        app_id: str,
        mode: OutputMode = "serve",
        *,
        save_path: Optional[str] = None,
        grpc_port: int = 9876,
        web_port: int = 9093,
        jpeg_quality: int = 75,
        colors: Optional[list] = None,
    ) -> None:
        self._logger = RerunLogger(
            app_id,
            mode,
            save_path=save_path,
            grpc_port=grpc_port,
            web_port=web_port,
            jpeg_quality=jpeg_quality,
        )
        self._colors = colors if colors is not None else PastelColors.COLORS

        self._K: Optional[np.ndarray] = None   # (C, 3, 3)
        self._E: Optional[np.ndarray] = None   # (C, 3, 4)
        self._img_height: Optional[int] = None
        self._img_width: Optional[int] = None

        self._faces: Optional[np.ndarray] = None
        self._gt_verts: Optional[np.ndarray] = None    # (P, L, V, 3)
        self._pred_verts: Optional[np.ndarray] = None  # (P, L, V, 3)
        self._joints_2d: Optional[np.ndarray] = None   # (P, L, C, J, 2)

    # -- Data registration ---------------------------------------------------

    def set_cameras(
        self,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        img_height: Optional[int] = None,
        img_width: Optional[int] = None,
    ) -> None:
        """Register camera calibration.

        Args:
            intrinsics: (C,3,3) or (P,L,C,3,3) — camera intrinsics.
            extrinsics: (C,3,4) or (P,L,C,3,4) — world-to-cam extrinsics.
            img_height: Image height in pixels. When provided alongside img_width,
                        sets the Pinhole resolution so 2D overlays align correctly.
            img_width:  Image width in pixels.
        """
        self._K, self._E = unpack_cameras(intrinsics, extrinsics)
        self._img_height = img_height
        self._img_width = img_width

    def set_faces(self, faces: Union[torch.Tensor, np.ndarray]) -> None:
        """Register SMPL face connectivity. Call once before run().

        Args:
            faces: (F, 3) int array of triangle indices. Pass smpl_faces or
                   SmplxLite().faces — whichever matches the vertex count
                   in set_gt_vertices / set_pred_vertices.
        """
        if isinstance(faces, torch.Tensor):
            faces = faces.cpu().numpy()
        self._faces = np.asarray(faces, dtype=np.int64)

    def set_gt_vertices(self, vertices: torch.Tensor) -> None:
        """Register ground-truth SMPL vertices.

        Args:
            vertices: (P, L, V, 3) world-space vertices, e.g. output of
                      smplx_w_to_verts(). Converted to float32 numpy immediately.
        """
        self._gt_verts = vertices.cpu().to(torch.float32).numpy()

    def set_pred_vertices(self, vertices: torch.Tensor) -> None:
        """Register predicted SMPL vertices (same contract as set_gt_vertices)."""
        self._pred_verts = vertices.cpu().to(torch.float32).numpy()

    def set_gt_joints_2d(
        self,
        joints: torch.Tensor,
    ) -> None:
        """Register 2D joint positions for keypoint overlay.

        Args:
            joints: (P, L, C, J, 2) pixel-space coordinates, or
                    (P, L, C, J, 3) camera-space 3D joints (will be
                    projected internally using the registered intrinsics).
        """
        if joints.shape[-1] == 3:
            # Project camera-space 3D joints to pixel coordinates.
            # joints: (P, L, C, J, 3), K: (C, 3, 3)
            if self._K is None:
                raise RuntimeError("Call set_cameras() before set_gt_joints_2d().")
            K = torch.from_numpy(self._K).to(joints.dtype)  # (C, 3, 3)
            pts = joints  # (P, L, C, J, 3)
            x = pts[..., 0] / pts[..., 2]
            y = pts[..., 1] / pts[..., 2]
            ones = torch.ones_like(x)
            norm = torch.stack([x, y, ones], dim=-1)  # (P, L, C, J, 3)
            # K: (C,3,3) broadcast over (P,L,C,J,3)
            px_h = torch.einsum("cij,plcjk->plcji", K, norm.unsqueeze(-1)).squeeze(-1)
            px = px_h[..., :2] / px_h[..., 2:3]
            joints = px

        self._joints_2d = joints.cpu().to(torch.float32).numpy()

    # -- Execution -----------------------------------------------------------

    def run(
        self,
        *,
        fps: float = 25.0,
        img_dirs: Optional[list] = None,
        n_frames: Optional[int] = None,
        floor_height: Optional[float] = None,
        show_images: bool = True,
        show_gt: bool = True,
        show_pred: bool = True,
        show_keypoints_2d: bool = True,
    ) -> None:
        """Execute the visualization frame loop.

        The ground plane is always logged (before the frame loop).
        Camera frustums (Pinhole + Transform3D) are always logged as
        static entities — they appear in the 3D view regardless of show_images.
        Image frames are only logged when show_images=True (expensive:
        disk I/O + JPEG encode per frame per camera).

        Args:
            fps:             Frames per second for the rerun timeline.
            img_dirs:        List of per-camera Path objects. Frame files are
                             expected as <img_dir>/<frame_id:05d>.jpg.
            n_frames:        Number of frames to render. Inferred from gt/pred
                             vertices if not provided.
            floor_height:    Ground plane Z height. Auto-computed from the 5th
                             percentile of per-frame vertex minima if None.
            show_images:     Log camera image frames. Disable for faster
                             rendering when images are not needed.
            show_gt:         Log ground-truth mesh layer.
            show_pred:       Log predicted mesh layer.
            show_keypoints_2d: Log 2D keypoint overlay on camera images.
        """
        logger = self._logger
        logger.fps = fps

        if self._K is None:
            raise RuntimeError("Call set_cameras() before run().")
        if self._faces is None:
            raise RuntimeError("Call set_faces() before run().")

        verts_ref = self._gt_verts if self._gt_verts is not None else self._pred_verts
        if verts_ref is None:
            raise RuntimeError("Call set_gt_vertices() or set_pred_vertices() before run().")

        P, L = verts_ref.shape[:2]
        if n_frames is None:
            n_frames = L

        C = self._K.shape[0]

        # Auto floor height: 5th percentile of per-frame vertex Z minima.
        if floor_height is None:
            floor_height = self._compute_floor_height()

        # Log static elements before the frame loop.
        logger.log_ground(floor_height=floor_height)
        for c in range(C):
            logger.log_camera(
                c,
                self._K[c],
                self._E[c],
                self._img_height,
                self._img_width,
            )

        # Frame loop.
        for frame_id in range(n_frames):
            logger.set_frame(frame_id)

            if show_images and img_dirs is not None:
                for c in range(min(C, len(img_dirs))):
                    img_path = Path(img_dirs[c]) / f"{frame_id:05d}.jpg"
                    logger.log_image_path(c, img_path)

            for p in range(P):
                color = self._colors[p % len(self._colors)]
                if show_gt and self._gt_verts is not None:
                    logger.log_mesh(
                        p,
                        self._gt_verts[p, frame_id],
                        self._faces,
                        color,
                        layer="gt",
                    )
                if show_pred and self._pred_verts is not None:
                    logger.log_mesh(
                        p,
                        self._pred_verts[p, frame_id],
                        self._faces,
                        color,
                        layer="pred",
                    )

            if show_keypoints_2d and self._joints_2d is not None:
                for p in range(P):
                    color = self._colors[p % len(self._colors)]
                    for c in range(C):
                        pts = self._joints_2d[p, frame_id, c]  # (J, 2)
                        logger.log_keypoints_2d(c, p, pts, color)

    # -- Internal ------------------------------------------------------------

    def _compute_floor_height(self) -> float:
        """5th percentile of per-frame vertex Z minima across all people."""
        candidates = []
        for verts in [self._gt_verts, self._pred_verts]:
            if verts is not None:
                # verts: (P, L, V, 3) — take Z (axis 2), min over V, then over P
                per_frame_min = verts[..., 2].min(axis=(0, 2))  # (L,)
                candidates.append(per_frame_min)
        if not candidates:
            return 0.0
        all_mins = np.concatenate(candidates)
        return float(np.percentile(all_mins, 5))
