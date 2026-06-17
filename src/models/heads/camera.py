"""Camera head for predicting 3D translation in world coordinates."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CameraHead(nn.Module):
    """Predicts per-camera weak-perspective params (s, tx, ty), converts to
    camera-space translation, then aggregates to a single world-space pelvis
    translation per person per frame.

    Input tokens: (P, L, C, D)
    Outputs:
        transl_w:  (P, L, 3)    - world-space pelvis translation
        weak_cam:  (P, L, C, 3) - weak-perspective params (s, tx, ty)
        transl_c:  (P, L, C, 3) - camera-space translation
    """

    def __init__(
        self,
        token_dim: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        default_scale_factor: float = 1.0,
    ):
        super().__init__()
        self.default_scale_factor = default_scale_factor

        self.weak_cam_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 3),  # (s, tx, ty)
        )
        # Residual initialisation: network learns a delta from (s=1, tx=0, ty=0)
        self.cam_init = nn.Parameter(torch.tensor([1.0, 0.0, 0.0]))

    def weak_cam_to_camera_translation(
        self,
        weak_cam: torch.Tensor,
        bbx_xys: torch.Tensor,
        K: torch.Tensor,
    ) -> torch.Tensor:
        """Convert weak-perspective params to camera-space 3D translation.

        Args:
            weak_cam: (P, L, C, 3) - (s, tx, ty)
            bbx_xys:  (P, L, C, 3) - bounding box (cx, cy, size) in pixels
            K:        (P, L, C, 3, 3) - camera intrinsics

        Returns:
            (P, L, C, 3) translation in camera coordinates
        """
        s, tx, ty = weak_cam[..., 0], weak_cam[..., 1], weak_cam[..., 2]
        focal_length = K[..., 0, 0]
        icx, icy = K[..., 0, 2], K[..., 1, 2]

        sb = F.softplus(s) * bbx_xys[..., 2] * self.default_scale_factor + 1e-8
        cx = 2 * (bbx_xys[..., 0] - icx) / sb
        cy = 2 * (bbx_xys[..., 1] - icy) / sb
        tz = 2 * focal_length / sb.clamp(min=0.3)

        return torch.stack([tx + cx, ty + cy, tz], dim=-1)

    def camera_to_world_translation(
        self,
        transl_c: torch.Tensor,
        extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        """Convert camera-space translation to world-space.

        Args:
            transl_c:   (P, L, C, 3) - translation in camera coordinates
            extrinsics: (P, L, C, 3, 4) - [R | t] where p_c = R @ p_w + t

        Returns:
            (P, L, C, 3) translation in world coordinates
        """
        # Force FP32: outdoor camera extrinsics can exceed FP16 range (65504)
        orig_dtype = transl_c.dtype
        with torch.amp.autocast("cuda", enabled=False):
            transl_c = transl_c.float()
            extrinsics = extrinsics.float()
            R = extrinsics[..., :3, :3]  # (P, L, C, 3, 3)
            t = extrinsics[..., :3, 3]   # (P, L, C, 3)
            transl_w = torch.einsum("...ij,...j->...i", R.transpose(-1, -2), transl_c - t)

        return transl_w.to(orig_dtype)

    def forward(
        self,
        tokens: torch.Tensor,
        bbx_xys: torch.Tensor,
        K: torch.Tensor,
        extrinsics: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """Forward pass.

        Args:
            tokens:     (P, L, C, D) - decoder output tokens
            bbx_xys:    (P, L, C, 3) - bounding boxes (cx, cy, size)
            K:          (P, L, C, 3, 3) - camera intrinsics
            extrinsics: (P, L, C, 3, 4) - camera extrinsics
            mask:       (P, L, C) - boolean mask of valid cameras (optional)

        Returns:
            transl_w:  (P, L, 3)
            weak_cam:  (P, L, C, 3)
            transl_c:  (P, L, C, 3)
        """
        weak_cam = self.weak_cam_head(tokens) + self.cam_init  # (P, L, C, 3)
        transl_c = self.weak_cam_to_camera_translation(weak_cam, bbx_xys, K)
        transl_w_per_cam = self.camera_to_world_translation(transl_c, extrinsics)

        # Masked mean across cameras: exclude padded cameras (bbx_size=0)
        if mask is not None:
            mask_f = mask.unsqueeze(-1).float()
            num_valid = mask_f.sum(dim=2).clamp(min=1)
            transl_w = (transl_w_per_cam * mask_f).sum(dim=2) / num_valid
        else:
            transl_w = transl_w_per_cam.mean(dim=2)

        return {
            "transl_w": transl_w,
            "weak_cam": weak_cam,
            "transl_c": transl_c,
        }
