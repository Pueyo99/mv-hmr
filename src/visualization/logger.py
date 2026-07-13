"""RerunLogger — all rr.* calls in one place.

Entity path convention:
    world/cameras/<cam_idx>                           Pinhole + Transform3D
    world/cameras/<cam_idx>/image                     EncodedImage (JPEG)
    world/cameras/<cam_idx>/image/<person_idx:02d>_keypoints  Points2D
    world/meshes/gt/<person_idx:02d>                  GT Mesh3D
    world/meshes/pred/<person_idx:02d>                Predicted Mesh3D
    world/ground                                      ground quad Mesh3D
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

import cv2
import numpy as np

from .helpers import orthonormalize, set_time, vertex_normals

OutputMode = Literal["serve", "save", "notebook"]

_CAM_ROOT = "world/cameras"
_MESH_ROOT = "world/meshes"
_GROUND_PATH = "world/ground"


class RerunLogger:
    """Thin wrapper around the rerun SDK.

    All rr.log calls live here. The class is intentionally stateless with
    respect to data — it holds no vertices or camera arrays — so it can be
    shared across datasets without coupling.

    Args:
        app_id:       Recording identifier shown in the rerun viewer.
        mode:         "serve"    → live viewer via gRPC + web viewer
                      "save"     → write .rrd file to save_path
                      "notebook" → rr.notebook_show() for Jupyter
        save_path:    Required when mode="save".
        grpc_port:    gRPC port (mode="serve" only).
        web_port:     Web viewer port (mode="serve" only).
        fps:          Frames per second; used by set_time helpers.
        jpeg_quality: JPEG quality for image logging (0–100).
    """

    def __init__(
        self,
        app_id: str,
        mode: OutputMode = "serve",
        *,
        save_path: Optional[str] = None,
        grpc_port: int = 9876,
        web_port: int = 9093,
        fps: float = 25.0,
        jpeg_quality: int = 75,
    ) -> None:
        import rerun as rr

        self._rr = rr
        self.fps = fps
        self.jpeg_quality = jpeg_quality
        self._faces: Optional[np.ndarray] = None  # cached on first log_mesh call

        rr.init(app_id, recording_id=uuid4())

        if mode == "serve":
            try:
                server_uri = rr.serve_grpc(grpc_port=grpc_port)
                rr.serve_web_viewer(connect_to=server_uri, web_port=web_port)
            except Exception:
                # Server may already be running; not fatal.
                pass
        elif mode == "save":
            if save_path is None:
                raise ValueError("save_path is required when mode='save'")
            rr.save(str(save_path))
        elif mode == "notebook":
            rr.notebook_show()
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

    # -- Timeline ------------------------------------------------------------

    def set_frame(self, frame_id: int) -> None:
        """Advance the rerun timeline to frame_id and set the coordinate system."""
        rr = self._rr
        set_time(frame_id, self.fps)
        rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # -- Cameras -------------------------------------------------------------

    def log_camera(
        self,
        cam_idx: int,
        K: np.ndarray,
        E: np.ndarray,
        img_height: Optional[int] = None,
        img_width: Optional[int] = None,
    ) -> None:
        """Log camera intrinsics and extrinsics as static entities.

        Args:
            cam_idx:    Camera index (used in entity path).
            K:          (3, 3) intrinsics matrix.
            E:          (3, 4) world-to-cam extrinsic. Row 3 ([0,0,0,1]) is implicit.
            img_height: Image height in pixels. When provided alongside img_width,
                        sets the Pinhole resolution so 2D overlays align correctly.
            img_width:  Image width in pixels.
        """
        rr = self._rr
        path = f"{_CAM_ROOT}/{cam_idx}"

        pinhole_kwargs = {"image_from_camera": K}
        if img_height is not None and img_width is not None:
            pinhole_kwargs["resolution"] = (img_width, img_height)

        rr.log(path, rr.Pinhole(**pinhole_kwargs), static=True)

        R_cw = orthonormalize(E[:3, :3])
        t_cw = E[:3, 3]
        R_wc = R_cw.T
        t_wc = -R_wc @ t_cw

        rr.log(
            path,
            rr.Transform3D(mat3x3=R_wc, translation=t_wc),
            static=True,
        )

    # -- Images --------------------------------------------------------------

    def log_image_bgr(self, cam_idx: int, frame_bgr: np.ndarray) -> None:
        """JPEG-compress a BGR frame and log it under the camera entity.

        Args:
            cam_idx:   Camera index.
            frame_bgr: (H, W, 3) uint8 BGR image (OpenCV convention).
        """
        rr = self._rr
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        ok, buf = cv2.imencode(".jpg", frame_bgr, encode_params)
        if not ok:
            return
        rr.log(
            f"{_CAM_ROOT}/{cam_idx}/image",
            rr.EncodedImage(contents=buf.tobytes(), media_type="image/jpeg"),
        )

    def log_image_path(self, cam_idx: int, image_path: str | Path) -> None:
        """Read an image file and log it. Convenience wrapper over log_image_bgr."""
        frame = cv2.imread(str(image_path))
        if frame is not None:
            self.log_image_bgr(cam_idx, frame)

    # -- Meshes --------------------------------------------------------------

    def log_mesh(
        self,
        person_idx: int,
        vertices: np.ndarray,
        faces: np.ndarray,
        color: tuple[int, int, int],
        *,
        layer: str = "gt",
    ) -> None:
        """Log a single-frame SMPL mesh with smooth normals.

        Vertex normals are always computed — they are required for the
        smooth Phong shading in the rerun viewer.

        Full Mesh3D archetype is logged every frame (not a static-topology +
        temporal-positions split) to avoid a rerun viewer bug where static
        frame-0 vertex positions are rendered even after temporal updates.

        Args:
            person_idx: Person index (used in entity path).
            vertices:   (V, 3) float32 vertex positions for this frame.
            faces:      (F, 3) int face indices. Cached after first call;
                        pass the same array every frame.
            color:      (R, G, B) tuple with values 0–255.
            layer:      "gt" or "pred" — controls the entity path prefix,
                        allowing both layers to be toggled independently
                        in the rerun viewer panel.
        """
        rr = self._rr

        if self._faces is None:
            self._faces = np.asarray(faces, dtype=np.int64)
        faces_i = self._faces

        normals = vertex_normals(vertices.astype(np.float32), faces_i)

        r, g, b = color
        rr.log(
            f"{_MESH_ROOT}/{layer}/{person_idx:02d}",
            rr.Mesh3D(
                vertex_positions=vertices,
                vertex_normals=normals,
                triangle_indices=faces_i.astype(np.uint32),
                albedo_factor=(r, g, b, 255),
            ),
        )

    # -- 2D Keypoints --------------------------------------------------------

    def log_keypoints_2d(
        self,
        cam_idx: int,
        person_idx: int,
        points_2d: np.ndarray,
        color: tuple[int, int, int],
        *,
        visibility: Optional[np.ndarray] = None,
    ) -> None:
        """Log 2D keypoints overlaid on a camera image.

        Args:
            cam_idx:    Camera index.
            person_idx: Person index.
            points_2d:  (J, 2) pixel coordinates.
            color:      (R, G, B) tuple with values 0–255.
            visibility: Optional (J,) float mask in [0, 1]. Joints with
                        visibility == 0 are dropped before logging.
        """
        rr = self._rr
        pts = points_2d
        if visibility is not None:
            mask = visibility > 0
            pts = pts[mask]
            if pts.shape[0] == 0:
                return

        r, g, b = color
        rr.log(
            f"{_CAM_ROOT}/{cam_idx}/image/{person_idx:02d}_keypoints",
            rr.Points2D(
                positions=pts,
                colors=np.tile(np.array([r, g, b], dtype=np.uint8), (len(pts), 1)),
            ),
        )

    # -- Ground Plane --------------------------------------------------------

    def log_ground(
        self,
        *,
        floor_height: float = 0.0,
        size: float = 10.0,
        up_axis: int = 2,
    ) -> None:
        """Log a static ground plane quad.

        Args:
            floor_height: Height of the ground plane along the up axis.
            size:         Half-extent of the ground quad in world units.
            up_axis:      Axis index for "up" (2 = Z, the default for
                          RIGHT_HAND_Z_UP coordinate system).
        """
        rr = self._rr
        plane_axes = [a for a in (0, 1, 2) if a != up_axis]
        a0, a1 = plane_axes
        corners = [(-size, size), (size, size), (-size, -size), (size, -size)]
        coords = np.zeros((4, 3), dtype=np.float64)
        for i, (c0, c1) in enumerate(corners):
            coords[i, a0] = c0
            coords[i, a1] = c1
            coords[i, up_axis] = floor_height

        normal = np.zeros(3, dtype=np.float64)
        normal[up_axis] = 1.0

        rr.log(
            _GROUND_PATH,
            rr.Mesh3D(
                vertex_positions=coords,
                triangle_indices=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.uint32),
                vertex_normals=np.tile(normal, (4, 1)),
                vertex_colors=np.tile(
                    np.array([80, 80, 80], dtype=np.uint8), (4, 1)
                ),
            ),
            static=True,
        )
