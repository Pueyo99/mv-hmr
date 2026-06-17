"""SMPL-X head for predicting body model parameters from transformer tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch3d.transforms import rotation_6d_to_matrix, matrix_to_rotation_6d


class ViewPersonAggregator(nn.Module):
    """Cross-attention aggregation: (P_total, L, C, D) -> (P_total, L, D).

    Two modes controlled by `multi_person`:

    - False (default): each person attends only over its own C camera views.
      Batch dim for SDPA is P_total * L. Suitable for single-person datasets.

    - True: each person attends over all P' * C tokens from its own sample
      (people + cameras). Requires `ptr` at forward time to recover the
      (B, P') structure from the flat P_total = B * P' dimension.
      Assumes uniform P' across the batch.

    In multi_person mode, max_people independent queries break person-slot symmetry.
    In single-person mode, a single shared query is used (no symmetry to break).
    """

    def __init__(
        self,
        token_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_people: int = 10,
        multi_person: bool = True,
    ):
        super().__init__()
        assert token_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.token_dim = token_dim
        self.multi_person = multi_person

        # One independently learned query per person slot — breaks permutation symmetry
        self.query = nn.Parameter(torch.zeros(max_people, token_dim))
        nn.init.trunc_normal_(self.query, std=0.02)

        self.norm = nn.LayerNorm(token_dim)
        self.q_proj = nn.Linear(token_dim, token_dim)
        self.k_proj = nn.Linear(token_dim, token_dim)
        self.v_proj = nn.Linear(token_dim, token_dim)
        self.out_proj = nn.Linear(token_dim, token_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        ptr: torch.Tensor = None,
    ) -> torch.Tensor:
        """Aggregate camera (and optionally person) context per person per frame.

        Args:
            x: (P_total, L, C, D) input tokens
            mask: (P_total, L, C) bool — True = valid camera, False = padded
            ptr: (B+1,) int — sample boundaries from torch_geometric batching.
                 Required when multi_person=True; ignored otherwise.

        Returns:
            (P_total, L, D) aggregated tokens
        """
        x_norm = self.norm(x)
        if self.multi_person and ptr is not None:
            return self._forward_multi(x, x_norm, mask, ptr)
        return self._forward_single(x, x_norm, mask)

    def _forward_single(
        self, x: torch.Tensor, x_norm: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        """Each person attends over its own C cameras. Batch = P_total * L."""
        P, L, C, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        # Single shared query expanded over P and L — no per-slot identity needed
        # since the single-person path has no cross-person symmetry to break.
        q = self.q_proj(
            self.query[0].reshape(1, 1, D).expand(P, L, D)  # (P, L, D)
        ).reshape(P * L, 1, H, Dh).transpose(1, 2)          # (P*L, H, 1, Dh)

        k = self.k_proj(x_norm).reshape(P * L, C, H, Dh).transpose(1, 2)  # (P*L, H, C, Dh)
        v = self.v_proj(x_norm).reshape(P * L, C, H, Dh).transpose(1, 2)  # (P*L, H, C, Dh)

        attn_bias = None
        if mask is not None:
            invalid = ~mask.reshape(P * L, C)
            attn_bias = torch.zeros(P * L, 1, 1, C, device=x.device, dtype=x.dtype)
            attn_bias.masked_fill_(invalid[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        # (P*L, H, 1, Dh) -> (P*L, D) -> (P, L, D)
        out = out.squeeze(2).reshape(P * L, D)
        out = self.dropout(self.out_proj(out))
        return out.reshape(P, L, D)

    def _forward_multi(
        self,
        x: torch.Tensor,
        x_norm: torch.Tensor,
        mask: torch.Tensor,
        ptr: torch.Tensor,
    ) -> torch.Tensor:
        """Each person attends over all P' * C tokens from its own sample.
        Batch = B * L, key sequence = P' * C.
        """
        P_total, L, C, D = x.shape
        H, Dh = self.num_heads, self.head_dim
        B = len(ptr) - 1
        P_prime = (ptr[1] - ptr[0]).item()  # people per sample (uniform)

        # Reshape to (B, P', L, C, D)
        x_norm_b = x_norm.reshape(B, P_prime, L, C, D)

        # Queries: first P' slots, expand over B and L -> (B*L, P', D)
        q = self.q_proj(
            self.query[:P_prime].unsqueeze(0).unsqueeze(0).expand(B, L, P_prime, D)
        ).reshape(B * L, P_prime, H, Dh).transpose(1, 2)  # (B*L, H, P', Dh)

        # Keys/Values: (B, P', L, C, D) -> (B, L, P'*C, D) -> (B*L, P'*C, H, Dh)
        k = self.k_proj(x_norm_b).permute(0, 2, 1, 3, 4).reshape(B, L, P_prime * C, D)
        v = self.v_proj(x_norm_b).permute(0, 2, 1, 3, 4).reshape(B, L, P_prime * C, D)
        k = k.reshape(B * L, P_prime * C, H, Dh).transpose(1, 2)  # (B*L, H, P'*C, Dh)
        v = v.reshape(B * L, P_prime * C, H, Dh).transpose(1, 2)  # (B*L, H, P'*C, Dh)

        attn_bias = None
        if mask is not None:
            # mask: (P_total, L, C) -> (B, P', L, C) -> (B*L, P'*C)
            invalid = ~mask.reshape(B, P_prime, L, C).permute(0, 2, 1, 3).reshape(B * L, P_prime * C)
            attn_bias = torch.zeros(B * L, 1, 1, P_prime * C, device=x.device, dtype=x.dtype)
            attn_bias.masked_fill_(invalid[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        # (B*L, H, P', Dh) -> (B*L, P', D) -> (B, P', L, D) -> (P_total, L, D)
        out = out.transpose(1, 2).reshape(B * L, P_prime, D)
        out = self.dropout(self.out_proj(out))
        return out.reshape(B, L, P_prime, D).permute(0, 2, 1, 3).reshape(P_total, L, D)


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
        num_heads: int = 8,
        max_people: int = 10,
        multi_person: bool = False,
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

        # View-person aggregator: cross-attention over joint (P,C) context (P,L,C,D) -> (P,L,D)
        self.camera_agg = ViewPersonAggregator(token_dim, num_heads, dropout, max_people, multi_person)

        # Betas head - aggregates across L dimension to get (P, 10)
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

        # Body pose head (excluding global_orient) - projects aggregated token to (P, L, J*6)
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

        # Contact head — predicts static confidence logits for 6 contact joints:
        # [L_Ankle(7), L_Foot(10), R_Ankle(8), R_Foot(11), L_Wrist(20), R_Wrist(21)]
        self.contact_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, 6),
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
        self,
        tokens: torch.Tensor,
        extrinsics: torch.Tensor = None,
        mask: torch.Tensor = None,
        ptr: torch.Tensor = None,
    ) -> dict:
        """Forward pass of SMPL-X head.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder
            extrinsics: (P, L, C, 3, 4) camera extrinsic matrices, required for
                       camera-to-world orientation transform
            mask: (P, L, C) bool — True = valid camera, False = padded

        Returns:
            Dictionary containing:
                - betas: (P, 10)
                - pose: (P, L, J, 6) - Full pose [global_orient + body joints], backward compat
                - global_orient_w: (P, L, 6) - Averaged world-space orientation
                - body_pose: (P, L, J-1, 6) - Body joints
                - expression: (P, L, 10)
                - global_orient_c: (P, L, C, 6) - Per-view camera-space orientation
        """
        P, L, C, D = tokens.shape

        # Aggregate camera dimension once for all coordinate-independent heads
        agg = self.camera_agg(tokens, mask, ptr)  # (P, L, D)

        # Betas: aggregate across L after camera aggregation
        betas = self.betas_head(agg).mean(dim=1)  # (P, 10)

        # Body pose: coordinate-system independent, use aggregated tokens
        body_pose = self.pose_head(agg)                      # (P, L, body_joints*6)
        body_pose = body_pose.reshape(P, L, self.body_pose_joints, 6)  # (P, L, J-1, 6)

        # Global orientation: predict per camera view in camera coordinates,
        # then transform to world and apply masked mean across cameras
        orient_cam = self.orient_head(tokens)  # (P, L, C, 6)
        orient_w_per_cam = self.camera_to_world_orient(orient_cam, extrinsics)  # (P, L, C, 6)

        if mask is not None:
            mask_f = mask.unsqueeze(-1).float()              # (P, L, C, 1)
            num_valid = mask_f.sum(dim=2).clamp(min=1)       # (P, L, 1)
            global_orient = (orient_w_per_cam * mask_f).sum(dim=2) / num_valid  # (P, L, 6)
        else:
            global_orient = orient_w_per_cam.mean(dim=2)     # (P, L, 6)

        # Reconstruct full pose tensor for backward compatibility with loss
        pose = torch.cat([global_orient.unsqueeze(2), body_pose], dim=2)  # (P, L, J, 6)

        # Expression: use aggregated tokens
        expression = self.expression_head(agg)               # (P, L, 10)

        # Contact: static confidence logits for 6 contact joints
        static_conf_logits = self.contact_head(agg)          # (P, L, 6)

        return {
            "betas": betas,
            "pose": pose,              # Full pose including global_orient (backward compat)
            "global_orient_w": global_orient,
            "body_pose": body_pose,
            "expression": expression,
            "global_orient_c": orient_cam,  # Per-view camera-space
            "static_conf_logits": static_conf_logits,
        }
