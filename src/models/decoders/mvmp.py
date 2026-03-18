"""Multi-View Multi-Person (MVMP) Attention Decoder.

This decoder uses L (frames) as the batch dimension and applies attention over
the (P, C) sequence — enabling multi-view AND multi-person reasoning.

Positional encoding strategy (head_dim split in half):
    - First half:  PRoPE (camera geometry) via projective matrices
    - Second half: RoPE (sinusoidal rotary encoding) along the person dimension

The MVMP block is designed to run before a temporal decoder (e.g., MVVScanDecoder)
so that multi-person information is mixed before temporal modeling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.cuda.amp import autocast
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp

from src.models.encoding.mvrope import (
    _apply_rotary_emb,
    _compute_projective_matrices,
    _get_rope_encoding,
)


class MVMPDecoderLayer(nn.Module):
    """Self-attention layer over (P, C) tokens with L as batch.

    Applies attention where each frame independently attends over all
    (person, camera) combinations, using:
    - PRoPE for camera geometry (first half of head_dim)
    - RoPE sinusoidal encoding along the person dimension (second half of head_dim)

    Input/Output shape: (L, P, C, D)

    Args:
        token_dim: Dimension of tokens
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to token dimension
        dropout: Dropout probability
        drop_path: Stochastic depth probability
    """

    def __init__(
        self,
        token_dim: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.token_dim = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.half_head_dim = self.head_dim // 2

        # Validate dimension constraints
        assert token_dim % num_heads == 0, (
            f"token_dim ({token_dim}) must be divisible by num_heads ({num_heads})"
        )
        assert self.head_dim % 8 == 0, (
            f"head_dim ({self.head_dim}) must be divisible by 8 for MVRoPE encoding"
        )

        # RoPE encoding for person dimension (second half of head_dim)
        # Sinusoidal — works for any number of people without retraining
        person_rope = _get_rope_encoding(self.half_head_dim)
        self.register_buffer("person_rope", person_rope, persistent=False)

        # Layer norms
        self.norm1 = nn.LayerNorm(token_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(token_dim, eps=1e-6)

        # Self-attention projections
        self.q_proj = nn.Linear(token_dim, token_dim)
        self.k_proj = nn.Linear(token_dim, token_dim)
        self.v_proj = nn.Linear(token_dim, token_dim)
        self.out_proj = nn.Linear(token_dim, token_dim)

        # Feed-forward network
        mlp_hidden_dim = int(token_dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=token_dim,
            hidden_features=mlp_hidden_dim,
            act_layer=nn.GELU,
            drop=dropout,
        )

        # Dropout and stochastic depth
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def _apply_person_rope(self, x: torch.Tensor, P: int) -> torch.Tensor:
        """Apply RoPE along the person dimension.

        Args:
            x: Tensor of shape (L, H, P, C, Dh/2)
            P: Number of people

        Returns:
            Tensor with RoPE applied along P dim, same shape
        """
        # Treat P as the "sequence" dimension for RoPE
        # Rearrange so P is the seq_dim (-2): (L, H, C, P, Dh/2)
        x = x.permute(0, 1, 3, 2, 4)
        x = _apply_rotary_emb(self.person_rope[:P], x, seq_dim=-2)
        # Restore: (L, H, P, C, Dh/2)
        return x.permute(0, 1, 3, 2, 4)

    @autocast(enabled=False)
    def _apply_prope(
        self, x: torch.Tensor, proj_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Apply projective rotation (PRoPE) to a tensor.

        Args:
            x: Shape (N, H, C, 1, D) where D must be divisible by 4
            proj_matrix: Shape (N, C, 4, 4) — always float32

        Returns:
            Rotated tensor of same shape as input
        """
        input_dtype = x.dtype
        x = x.float()
        # Group last dim into chunks of 4 for 4x4 matrix multiply
        x_grouped = rearrange(x, "n h c s (d4 four) -> n h c s d4 four", four=4)
        # proj_matrix (N, C, 4, 4): broadcast over H, s, and d4 dims
        out = torch.einsum(
            "n c i j, n h c s d j -> n h c s d i", proj_matrix, x_grouped
        )
        return rearrange(out, "n h c s d4 four -> n h c s (d4 four)").to(input_dtype)

    def self_attention_with_mvmp_encoding(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        K_cam: torch.Tensor,
        img_size: torch.Tensor,
    ) -> torch.Tensor:
        """Self-attention over (P, C) with PRoPE + person embeddings.

        Args:
            x: Input tensor of shape (L, P, C, D)
            E: Camera extrinsics of shape (P, C, 3, 4)
            K_cam: Camera intrinsics of shape (P, C, 3, 3)
            img_size: Image size of shape (P, C, 2)

        Returns:
            Output tensor of shape (L, P, C, D)
        """
        L, P, C, D = x.shape

        # Project to Q, K, V: each (L, P, C, D)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to multi-head using einops for explicit control:
        # (L, P, C, D) -> (L, H, P, C, Dh)
        q = rearrange(q, "l p c (h d) -> l h p c d", h=self.num_heads)
        k = rearrange(k, "l p c (h d) -> l h p c d", h=self.num_heads)
        v = rearrange(v, "l p c (h d) -> l h p c d", h=self.num_heads)

        # --- Positional encoding ---
        # Split each head dim: first half = PRoPE (cameras), second half = person emb

        # First half: PRoPE (camera geometry)
        q_cam = q[..., :self.half_head_dim]   # (L, H, P, C, Dh/2)
        k_cam = k[..., :self.half_head_dim]
        v_cam = v[..., :self.half_head_dim]

        # For PRoPE we need shape (N, H, C, seq, Dh/2) where N=L*P, seq=1
        q_cam = rearrange(q_cam, "l h p c d -> (l p) h c 1 d")
        k_cam = rearrange(k_cam, "l h p c d -> (l p) h c 1 d")
        v_cam = rearrange(v_cam, "l h p c d -> (l p) h c 1 d")

        # Compute projective matrices: (P, C, 4, 4)
        P_mat, P_T, P_inv = _compute_projective_matrices(E, K_cam, img_size)

        # Expand projection matrices for L frames: (P, C, 4, 4) -> (L*P, C, 4, 4)
        P_mat_exp = P_mat.unsqueeze(0).expand(L, -1, -1, -1, -1)  # (L, P, C, 4, 4)
        P_mat_exp = rearrange(P_mat_exp, "l p c i j -> (l p) c i j")
        P_T_exp = P_T.unsqueeze(0).expand(L, -1, -1, -1, -1)
        P_T_exp = rearrange(P_T_exp, "l p c i j -> (l p) c i j")
        P_inv_exp = P_inv.unsqueeze(0).expand(L, -1, -1, -1, -1)
        P_inv_exp = rearrange(P_inv_exp, "l p c i j -> (l p) c i j")

        # Apply PRoPE
        q_cam = self._apply_prope(q_cam, P_T_exp)    # Q uses P^T
        k_cam = self._apply_prope(k_cam, P_inv_exp)   # K uses P^{-1}
        v_cam = self._apply_prope(v_cam, P_inv_exp)   # V uses P^{-1}

        # Reshape back: (L*P, H, C, 1, Dh/2) -> (L, H, P, C, Dh/2)
        q_cam = rearrange(q_cam, "(l p) h c 1 d -> l h p c d", l=L, p=P)
        k_cam = rearrange(k_cam, "(l p) h c 1 d -> l h p c d", l=L, p=P)
        v_cam = rearrange(v_cam, "(l p) h c 1 d -> l h p c d", l=L, p=P)

        # Second half: RoPE along person dimension (applied to Q and K)
        q_person = q[..., self.half_head_dim:]    # (L, H, P, C, Dh/2)
        k_person = k[..., self.half_head_dim:]
        v_person = v[..., self.half_head_dim:]

        q_person = self._apply_person_rope(q_person, P)
        k_person = self._apply_person_rope(k_person, P)

        # Recombine halves: (L, H, P, C, Dh)
        q_encoded = torch.cat([q_cam, q_person], dim=-1)
        k_encoded = torch.cat([k_cam, k_person], dim=-1)
        v_encoded = torch.cat([v_cam, v_person], dim=-1)

        # Flatten (P, C) for attention: (L, H, P, C, Dh) -> (L*H, P*C, Dh)
        q_flat = rearrange(q_encoded, "l h p c d -> (l h) (p c) d")
        k_flat = rearrange(k_encoded, "l h p c d -> (l h) (p c) d")
        v_flat = rearrange(v_encoded, "l h p c d -> (l h) (p c) d")

        # Scaled dot-product attention over P*C tokens
        out_flat = F.scaled_dot_product_attention(
            q_flat, k_flat, v_flat, dropout_p=0.0
        )

        # Reshape back: (L*H, P*C, Dh) -> (L, H, P, C, Dh)
        out = rearrange(
            out_flat, "(l h) (p c) d -> l h p c d", l=L, h=self.num_heads, p=P, c=C
        )

        # Apply inverse PRoPE on the camera half of the output
        out_cam = out[..., :self.half_head_dim]
        out_person = out[..., self.half_head_dim:]

        out_cam = rearrange(out_cam, "l h p c d -> (l p) h c 1 d")
        out_cam = self._apply_prope(out_cam, P_mat_exp)  # Output uses P (forward)
        out_cam = rearrange(out_cam, "(l p) h c 1 d -> l h p c d", l=L, p=P)

        out = torch.cat([out_cam, out_person], dim=-1)

        # Combine heads and project: (L, H, P, C, Dh) -> (L, P, C, D)
        out = rearrange(out, "l h p c d -> l p c (h d)")
        out = self.out_proj(out)

        return out

    def forward(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tokens of shape (L, P, C, D)
            E: Camera extrinsics of shape (P, C, 3, 4)
            K: Camera intrinsics of shape (P, C, 3, 3)
            img_size: Image size of shape (P, C, 2)

        Returns:
            Updated tokens of shape (L, P, C, D)
        """
        # 1. Self-attention with residual
        x_norm = self.norm1(x)
        attn_out = self.self_attention_with_mvmp_encoding(x_norm, E, K, img_size)
        x = x + self.drop_path(self.dropout(attn_out))

        # 2. FFN with residual
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        x = x + self.drop_path(self.dropout(mlp_out))

        return x


class MVMPDecoder(nn.Module):
    """Multi-View Multi-Person decoder.

    Stack of MVMPDecoderLayer modules. Takes input in (P, L, C, D) format,
    transposes to (L, P, C, D) internally, processes, then transposes back.

    Args:
        num_layers: Number of MVMP layers (default: 1)
        token_dim: Token embedding dimension
        num_heads: Number of attention heads
        max_people: Maximum number of people for learned embeddings
        mlp_ratio: MLP hidden dim ratio
        dropout: Dropout probability
        drop_path_rate: Maximum stochastic depth rate
    """

    def __init__(
        self,
        num_layers: int = 1,
        token_dim: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]

        self.layers = nn.ModuleList(
            [
                MVMPDecoderLayer(
                    token_dim=token_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                )
                for i in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(token_dim, eps=1e-6)

    def forward(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tokens of shape (P, L, C, D)
            E: Camera extrinsics of shape (P, C, 3, 4)
            K: Camera intrinsics of shape (P, C, 3, 3)
            img_size: Image size of shape (P, C, 2)

        Returns:
            Output tokens of shape (P, L, C, D)
        """
        # Transpose: (P, L, C, D) -> (L, P, C, D) — L becomes batch
        x = x.transpose(0, 1)

        # Camera params may arrive as (P, L, C, ...) from the training pipeline.
        # They are constant across frames, so take the first frame to get (P, C, ...).
        if E.dim() == 4:        # already (P, C, 3, 4)
            E_cam, K_cam, img_sz = E, K, img_size
        else:                   # (P, L, C, ...)
            E_cam = E[:, 0]     # (P, C, 3, 4)
            K_cam = K[:, 0]     # (P, C, 3, 3)
            img_sz = img_size[:, 0]  # (P, C, 2)

        for layer in self.layers:
            x = layer(x, E_cam, K_cam, img_sz)

        x = self.norm(x)

        # Transpose back: (L, P, C, D) -> (P, L, C, D)
        x = x.transpose(0, 1)

        return x
