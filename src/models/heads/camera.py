"""Camera head for predicting 3D translation in world coordinates."""

from typing import Literal, Optional

import torch
import torch.nn as nn


class CameraHead(nn.Module):
    """Camera head that predicts 3D pelvis translation in world coordinates.

    Supports two prediction modes:
    1. "world_direct": Directly predict world-space translation (P, L, 3)
    2. "weak_perspective": Predict per-camera weak perspective params (s, tx, ty),
       convert to camera-space translation, then aggregate to world-space

    Takes output tokens of shape (P, L, C, D) where:
        P = number of people
        L = number of frames
        C = number of camera views
        D = token embedding dimension

    Outputs:
        - transl_w: (P, L, 3) - 3D translation in world coordinates (pelvis position)

    The head aggregates information across all camera views to predict a single
    world-space translation per person per frame. Optional temporal consistency
    can be applied via 1D temporal convolution.
    """

    def __init__(
        self,
        token_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        temporal_consistency: bool = False,
        temporal_kernel_size: int = 5,
        prediction_mode: Literal["world_direct", "weak_perspective"] = "world_direct",
    ):
        """Initialize Camera head.

        Args:
            token_dim: Dimension of input tokens
            hidden_dim: Hidden dimension for MLP layers
            dropout: Dropout probability
            temporal_consistency: Whether to apply temporal smoothing
            temporal_kernel_size: Kernel size for temporal convolution (odd number recommended)
            prediction_mode: "world_direct" for direct world prediction or
                           "weak_perspective" for weak perspective camera params
        """
        super().__init__()

        self.token_dim = token_dim
        self.hidden_dim = hidden_dim
        self.temporal_consistency = temporal_consistency
        self.prediction_mode = prediction_mode

        if prediction_mode == "world_direct":
            # Direct world translation prediction head
            self.transl_head = nn.Sequential(
                nn.LayerNorm(token_dim),
                nn.Linear(token_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 3),  # Predict (x, y, z) in world coords
            )
        elif prediction_mode == "weak_perspective":
            # Weak perspective camera parameter prediction head
            # Predicts (s, tx, ty) per camera view
            self.weak_cam_head = nn.Sequential(
                nn.LayerNorm(token_dim),
                nn.Linear(token_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 3),  # Predict (s, tx, ty)
            )
        else:
            raise ValueError(f"Unknown prediction_mode: {prediction_mode}")

        # Optional temporal consistency module
        if temporal_consistency:
            # 1D temporal convolution for smoothing
            # Uses padding to maintain sequence length
            padding = (temporal_kernel_size - 1) // 2
            self.temporal_conv = nn.Sequential(
                nn.Conv1d(
                    in_channels=3,
                    out_channels=3,
                    kernel_size=temporal_kernel_size,
                    padding=padding,
                    groups=3,  # Depthwise convolution (separate for x, y, z)
                ),
                nn.BatchNorm1d(3),
            )
        else:
            self.temporal_conv = None

    def apply_temporal_smoothing(self, transl: torch.Tensor) -> torch.Tensor:
        """Apply temporal smoothing via 1D convolution.

        Args:
            transl: (P, L, 3) translation predictions

        Returns:
            smoothed: (P, L, 3) temporally smoothed translations
        """
        P, L, _ = transl.shape

        # Reshape for Conv1d: (P, 3, L)
        transl_t = transl.transpose(1, 2)  # (P, 3, L)

        # Apply temporal convolution
        smoothed_t = self.temporal_conv(transl_t)  # (P, 3, L)

        # Reshape back: (P, L, 3)
        smoothed = smoothed_t.transpose(1, 2)

        # Residual connection: blend original and smoothed
        # This allows the network to learn how much smoothing to apply
        alpha = 0.7  # Weight for smoothed version
        output = alpha * smoothed + (1 - alpha) * transl

        return output

    def weak_cam_to_camera_translation(
        self,
        weak_cam: torch.Tensor,
        bbx_xys: torch.Tensor,
        K: torch.Tensor,
    ) -> torch.Tensor:
        """Convert weak perspective camera parameters to 3D translation in camera coordinates.

        This follows the standard weak perspective camera model used in HMR/CLIFF.

        Args:
            weak_cam: (P, L, C, 3) weak perspective params (s, tx, ty)
            bbx_xys: (P, L, C, 3) bounding box (center_x, center_y, size)
            K: (P, L, C, 3, 3) camera intrinsic matrices

        Returns:
            cam_t: (P, L, C, 3) translation in camera coordinates (x, y, z)
        """
        s, tx, ty = weak_cam[..., 0], weak_cam[..., 1], weak_cam[..., 2]
        focal_length = K[..., 0, 0]

        # Principal point
        icx = K[..., 0, 2]
        icy = K[..., 1, 2]

        # Compute camera translation
        sb = s * bbx_xys[..., 2]  # scaled box size
        cx = 2 * (bbx_xys[..., 0] - icx) / (sb + 1e-9)
        cy = 2 * (bbx_xys[..., 1] - icy) / (sb + 1e-9)
        tz = 2 * focal_length / (sb + 1e-9)

        cam_t = torch.stack([tx + cx, ty + cy, tz], dim=-1)
        return cam_t

    def camera_to_world_translation(
        self,
        transl_c: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Convert translation from camera coordinates to world coordinates.

        Args:
            transl_c: (P, L, C, 3) translation in camera coordinates
            extrinsics: (P, L, C, 3, 4) or (P, L, C, 4, 4) camera extrinsic matrices [R|t]
                       where world_to_cam: p_c = R @ p_w + t

        Returns:
            transl_w: (P, L, C, 3) translation in world coordinates
        """
        # Extract rotation and translation from extrinsics
        R = extrinsics[..., :3, :3]  # (P, L, C, 3, 3)
        t = extrinsics[..., :3, 3]  # (P, L, C, 3)

        # Camera to world: p_w = R^T @ (p_c - t)
        # For translation (pelvis position), same formula applies
        R_inv = R.transpose(-1, -2)  # (P, L, C, 3, 3)

        # transl_w = R^T @ (transl_c - t)
        transl_w = torch.einsum("...ij,...j->...i", R_inv, transl_c - t)

        return transl_w

    def forward_world_direct(self, tokens: torch.Tensor) -> dict:
        """Forward pass for direct world prediction mode.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder

        Returns:
            Dictionary containing:
                - transl_w: (P, L, 3) - 3D translation in world coordinates
                - per_view_transl: (P, L, C, 3) - Per-view predictions before aggregation
        """
        P, L, C, D = tokens.shape

        # Predict translation for each view independently
        # (P, L, C, D) -> (P, L, C, 3)
        per_view_transl = self.transl_head(tokens)

        # Aggregate across views to get final world translation
        # (P, L, C, 3) -> (P, L, 3)
        transl_w = per_view_transl.mean(dim=2)

        # Optional temporal smoothing
        if self.temporal_conv is not None:
            transl_w = self.apply_temporal_smoothing(transl_w)

        return {
            "transl_w": transl_w,
            "per_view_transl": per_view_transl,
        }

    def forward_weak_perspective(
        self,
        tokens: torch.Tensor,
        bbx_xys: torch.Tensor,
        K: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> dict:
        """Forward pass for weak perspective camera mode.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder
            bbx_xys: (P, L, C, 3) bounding boxes (center_x, center_y, size)
            K: (P, L, C, 3, 3) camera intrinsic matrices
            extrinsics: (P, L, C, 3, 4) camera extrinsic matrices

        Returns:
            Dictionary containing:
                - transl_w: (P, L, 3) - 3D translation in world coordinates
                - weak_cam: (P, L, C, 3) - Weak perspective camera params (s, tx, ty)
                - transl_c: (P, L, C, 3) - Per-camera translation in camera coords
                - transl_w_per_cam: (P, L, C, 3) - Per-camera translation in world coords
        """
        P, L, C, D = tokens.shape

        # Predict weak perspective camera parameters per view
        # (P, L, C, D) -> (P, L, C, 3)
        weak_cam = self.weak_cam_head(tokens)

        # Convert to camera-space translation
        # (P, L, C, 3) -> (P, L, C, 3)
        transl_c = self.weak_cam_to_camera_translation(weak_cam, bbx_xys, K)

        # Convert to world-space translation per camera
        # (P, L, C, 3) -> (P, L, C, 3)
        transl_w_per_cam = self.camera_to_world_translation(transl_c, extrinsics)

        # Aggregate across cameras to get final world translation
        # (P, L, C, 3) -> (P, L, 3)
        transl_w = transl_w_per_cam.mean(dim=2)

        # Optional temporal smoothing
        if self.temporal_conv is not None:
            transl_w = self.apply_temporal_smoothing(transl_w)

        return {
            "transl_w": transl_w,
            "weak_cam": weak_cam,
            "transl_c": transl_c,
            "transl_w_per_cam": transl_w_per_cam,
        }

    def forward(
        self,
        tokens: torch.Tensor,
        bbx_xys: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
        extrinsics: Optional[torch.Tensor] = None,
    ) -> dict:
        """Forward pass of camera head.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder
            bbx_xys: (P, L, C, 3) bounding boxes - required for weak_perspective mode
            K: (P, L, C, 3, 3) intrinsics - required for weak_perspective mode
            extrinsics: (P, L, C, 3, 4) extrinsics - required for weak_perspective mode

        Returns:
            Dictionary containing at minimum:
                - transl_w: (P, L, 3) - 3D translation in world coordinates
        """
        if self.prediction_mode == "world_direct":
            return self.forward_world_direct(tokens)

        elif self.prediction_mode == "weak_perspective":
            if bbx_xys is None or K is None or extrinsics is None:
                raise ValueError(
                    "weak_perspective mode requires bbx_xys, K, and extrinsics"
                )

            return self.forward_weak_perspective(tokens, bbx_xys, K, extrinsics)
