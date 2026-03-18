"""SMPL-X head for predicting body model parameters from transformer tokens."""

import torch
import torch.nn as nn
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d


class SMPLXHead(nn.Module):
    """SMPL-X head that predicts body model parameters from cross-attention output tokens.

    Takes output tokens of shape (P, L, C, D) where:
        P = number of people
        L = number of frames
        C = number of camera views
        D = token embedding dimension

    Global orientation is predicted per camera view in camera coordinates, then
    transformed to world coordinates using extrinsics and averaged across views.
    Body pose is coordinate-system independent and averaged across views directly.

    Outputs:
        - betas: (P, 10) - Shape parameters, aggregated across L and C
        - pose: (P, L, J, 6) - Full body pose (global_orient + body joints) in 6D rotation
        - global_orient: (P, L, 6) - Averaged world-space orientation
        - body_pose: (P, L, J-1, 6) - Body joints in 6D rotation, aggregated across C
        - expression: (P, L, 10) - Facial expression per frame, aggregated across C
        - global_orient_cam: (P, L, C, 6) - Per-view camera-space orientation
        - global_orient_w_per_cam: (P, L, C, 6) - Per-view world-space orientation
    """

    def __init__(
        self,
        token_dim: int = 512,
        betas_dim: int = 10,
        pose_dim: int = 54,  # Total joints including global_orient
        expression_dim: int = 10,
        dropout: float = 0.1,
    ):
        """Initialize SMPL-X head.

        Args:
            token_dim: Dimension of input tokens
            betas_dim: Dimension of shape parameters (default: 10)
            pose_dim: Total number of pose joints including global_orient (default: 54)
            expression_dim: Dimension of expression parameters (default: 10)
            dropout: Dropout probability
        """
        super().__init__()

        self.token_dim = token_dim
        self.betas_dim = betas_dim
        self.pose_dim = pose_dim  # Total joints including global_orient
        self.body_pose_joints = pose_dim - 1  # Body joints excluding global_orient
        self.expression_dim = expression_dim

        # Betas head - aggregates across L, C dimensions to get (P, 10)
        self.betas_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, betas_dim),
        )

        # Global orientation head - predicts per camera view in camera coordinates
        # Outputs (P, L, C, 6), transformed to world coords before averaging
        self.orient_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 6),  # 1 joint × 6D rotation
        )

        # Body pose head (excluding global_orient) - outputs (P, L, C, J*6), then aggregates C
        self.pose_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, self.body_pose_joints * 6),
        )

        # Expression head - outputs (P, L, C, 10), then aggregates C
        self.expression_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, expression_dim),
        )

    def camera_to_world_orient(
        self,
        orient_cam: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Transform per-camera orientations from camera to world coordinates.

        Args:
            orient_cam: (P, L, C, 6) orientation in 6D rotation, camera coordinates
            extrinsics: (P, L, C, 3, 4) or (P, L, C, 4, 4) camera extrinsic matrices [R|t]
                       where world_to_cam: p_c = R @ p_w + t

        Returns:
            orient_w: (P, L, C, 6) orientation in 6D rotation, world coordinates
        """
        # Convert 6D to rotation matrices
        R_cam = rotation_6d_to_matrix(orient_cam)  # (P, L, C, 3, 3)

        # Extract world-to-camera rotation and invert
        R_w2c = extrinsics[..., :3, :3]  # (P, L, C, 3, 3)
        R_c2w = R_w2c.transpose(-1, -2)  # (P, L, C, 3, 3)

        # R_world = R_c2w @ R_cam
        R_world = torch.einsum("...ij,...jk->...ik", R_c2w, R_cam)  # (P, L, C, 3, 3)

        # Convert back to 6D
        orient_w = matrix_to_rotation_6d(R_world)  # (P, L, C, 6)
        return orient_w

    def forward(
        self, tokens: torch.Tensor, extrinsics: torch.Tensor = None
    ) -> dict:
        """Forward pass of SMPL-X head.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder
            extrinsics: (P, L, C, 3, 4) camera extrinsic matrices, required for
                       camera-to-world orientation transform

        Returns:
            Dictionary containing:
                - betas: (P, 10)
                - pose: (P, L, J, 6) - Full pose [global_orient + body joints], backward compat
                - global_orient: (P, L, 6) - Averaged world-space orientation
                - body_pose: (P, L, J-1, 6) - Body joints
                - expression: (P, L, 10)
                - global_orient_cam: (P, L, C, 6) - Per-view camera-space orientation
                - global_orient_w_per_cam: (P, L, C, 6) - Per-view world-space orientation
        """
        P, L, C, D = tokens.shape

        # Betas: aggregate across L and C dimensions
        betas = self.betas_head(tokens).mean(dim=(1, 2)) # (P, 10)

        # Global orientation: predict per camera view in camera coordinates
        orient_cam = self.orient_head(tokens)  # (P, L, C, 6)

        # Transform camera-space orient to world-space per camera
        orient_w_per_cam = self.camera_to_world_orient(
                orient_cam, extrinsics
            )  # (P, L, C, 6)

        # Average across cameras to get final world orientation
        global_orient = orient_w_per_cam.mean(dim=2)  # (P, L, 6)

        # Body pose: aggregate across C (coordinate-system independent)
        body_pose = self.pose_head(tokens)  # (P, L, C, body_joints*6)
        body_pose = body_pose.mean(dim=2)  # (P, L, body_joints*6)
        body_pose = body_pose.reshape(P, L, self.body_pose_joints, 6)  # (P, L, J-1, 6)

        # Reconstruct full pose tensor for backward compatibility with loss
        pose = torch.cat(
            [global_orient.unsqueeze(2), body_pose], dim=2
        )  # (P, L, J, 6)

        # Expression: aggregate across C
        expression = self.expression_head(tokens)  # (P, L, C, 10)
        expression = expression.mean(dim=2)  # (P, L, 10)

        return {
            "betas": betas,
            "pose": pose,  # Full pose including global_orient (backward compat)
            "global_orient_w": global_orient,  # Averaged world orient
            "body_pose": body_pose,  # Body joints only
            "expression": expression,
            "global_orient_c": orient_cam,  # Per-view camera-space
        }
