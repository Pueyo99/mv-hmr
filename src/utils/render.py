from typing import Optional

import numpy as np
import torch
from pytorch3d.renderer import (
    Materials,
    MeshRasterizer,
    PerspectiveCameras,
    PointLights,
    RasterizationSettings,
    SoftPhongShader,
    TexturesVertex,
)
from pytorch3d.renderer import MeshRenderer as PyTorch3DMeshRenderer
from pytorch3d.structures import Meshes, join_meshes_as_scene

from src.utils.smplx_lite import SmplxLite


class MeshRenderer:
    def __init__(
        self,
        image_height: int,
        image_width: int,
        faces: torch.Tensor,
        device: str = "cuda",
    ):
        """
        Initialize the mesh renderer.

        Args:
            image_height: Height of the output image
            image_width: Width of the output image
            device: Device to run computations on
        """
        self.image_height = image_height
        self.image_width = image_width
        self.device = device

        if not isinstance(faces, torch.Tensor):
            self.faces = torch.tensor(faces, dtype=torch.long, device=device)
        else:
            self.faces = faces.to(device=device)

        # Initialize camera parameters
        self.R = (
            torch.diag(torch.tensor([1, 1, 1])).float().to(self.device).unsqueeze(0)
        )
        self.T = torch.tensor([0, 0, 0]).unsqueeze(0).float().to(self.device)

        # SIMPLE FIX: Better lighting setup
        self.lights = PointLights(
            device=device,
            location=[[0.0, 0.0, -10.0]],  # Single light, closer to camera
            # ambient_color=[[0.4, 0.4, 0.4]], # Higher ambient to prevent pure black
            # diffuse_color=[[0.6, 0.6, 0.6]], # Lower diffuse to prevent oversaturation
        )

    def _create_camera(self, camera_matrix: torch.Tensor) -> PerspectiveCameras:
        """Create camera from intrinsic matrix."""

        if camera_matrix.dim() == 2:
            camera_matrix = camera_matrix.unsqueeze(0)

        K = torch.zeros((camera_matrix.shape[0], 4, 4)).to(device=self.device)
        K[:, :3, :3] = camera_matrix.clone()

        # PyTorch3D coordinate system is flipped, so we need to flip cx and cy
        K[:, 0, 2] = self.image_width - K[:, 0, 2]
        K[:, 1, 2] = self.image_height - K[:, 1, 2]

        K[:, 2, 2] = 0
        K[:, 2, -1] = 1
        K[:, -1, 2] = 1

        image_size = (
            torch.tensor([self.image_height, self.image_width], device=self.device)
            .unsqueeze(0)
            .repeat(K.shape[0], 1)
        )

        camera = PerspectiveCameras(
            device=self.device,
            R=self.R.mT.repeat(K.shape[0], 1, 1),
            T=self.T.repeat(K.shape[0], 1),
            K=K,
            image_size=image_size,
            in_ndc=False,
        )
        return camera

    def _create_renderer(self, image_size):
        """Create the PyTorch3D renderer."""
        return PyTorch3DMeshRenderer(
            rasterizer=MeshRasterizer(
                raster_settings=RasterizationSettings(
                    image_size=image_size,
                    blur_radius=1e-5,
                    bin_size=100,
                    max_faces_per_bin=int(1e5),
                ),
            ),
            shader=SoftPhongShader(
                device=self.device,
                lights=self.lights,
            ),
        )

    def render(
        self,
        vertices: torch.Tensor,  # (N, 3) - 3D vertices
        camera_matrix: torch.Tensor,  # (3, 3) - intrinsic matrix
        background: Optional[np.ndarray] = None,  # (H, W, 3) - background image
        vertex_colors: Optional[torch.Tensor] = None,  # (N, 3) - RGB colors per vertex
    ) -> torch.Tensor:
        """
        Render a mesh given vertices, faces, and camera parameters.

        Args:
            vertices (torch.Tensor): 3D vertices with shape (N, 3) or (B, N, 3)
            camera_matrix (torch.Tensor): Camera intrinsic matrix with shape (3, 3).
            background (np.ndarray, optional): Background image with shape (H, W, 3).
            vertex_colors (torch.Tensor, optional): RGB colors per vertex. Can be:
                - Single color for all vertices with shape (3,)
                - Per-batch colors with shape (B, 3)
                - Per-vertex colors with shape (N, 3)
                Defaults to None (red color).

        Returns:
            torch.Tensor: Rendered image with shape (H, W, 3). If background is
                provided, returns the background image with the rendered mesh overlaid.
        """
        # Move tensors to device
        vertices = vertices.to(self.device)
        camera_matrix = camera_matrix.to(self.device)

        # Prepare vertices and faces for PyTorch3D (add batch dimension)
        if vertices.dim() == 2:
            vertices = vertices.unsqueeze(0)  # (1, N, 3)
            faces = self.faces.unsqueeze(0)  # (1, M, 3)
        else:
            faces = self.faces.unsqueeze(0).repeat(vertices.shape[0], 1, 1)  # (B, M, 3)

        if vertex_colors is None:
            vertex_colors = torch.tensor([0.8, 0.1, 0.1]).to(self.device)
        else:
            vertex_colors = vertex_colors.to(self.device)

        # Convert RGB to BGR for PyTorch3D rendering
        vertex_colors = vertex_colors.flip(-1)

        if vertex_colors.dim() == 1:  # Single color for all vertices
            verts_features = vertex_colors.reshape(1, 1, 3).repeat(
                vertices.shape[0], vertices.shape[1], 1
            )
        else:  # Per-vertex colors
            verts_features = (
                vertex_colors.unsqueeze(1)
                .repeat(1, vertices.shape[1], 1)
                .to(self.device)
            )

        # Create mesh
        textures = TexturesVertex(verts_features=verts_features)
        mesh = Meshes(verts=vertices, faces=faces, textures=textures)

        mesh = join_meshes_as_scene(mesh)

        # Create camera and renderer
        camera = self._create_camera(camera_matrix)
        renderer = self._create_renderer((self.image_height, self.image_width))

        # Material properties
        materials = Materials(
            device=self.device,
            specular_color=[[0.8, 0.8, 0.8]],
            shininess=[10.0],
        )

        # Render
        results = torch.flip(
            renderer(mesh, materials=materials, cameras=camera, lights=self.lights),
            [1, 2],
        )

        rgb = results[..., :3].cpu().numpy() * 255

        if background is None:
            return rgb

        mask = (results[..., -1] > 1e-3).squeeze().cpu().numpy()
        background[mask] = rgb[:, mask]

        return background

    @staticmethod
    def get_verts_faces(smplx_input: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Get vertices and faces from SMPL-X model given input parameters."""
        device = smplx_input["body_pose"].device
        bm = SmplxLite().to(device)

        faces = bm.faces
        verts = bm(**smplx_input)

        return verts, faces
