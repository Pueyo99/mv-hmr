import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import einsum, rearrange, repeat
from torch.cuda.amp import autocast


def _get_rope_encoding(latent_dim, max_seq_len=4096):
    """Return: (L_max, D)"""
    t = torch.arange(max_seq_len).float()
    freqs = 1.0 / (10000 ** (torch.arange(0, latent_dim, 2).float() / latent_dim))
    freqs = torch.einsum("i, j -> i j", t, freqs)
    freqs = repeat(freqs, "i j -> i (j r)", r=2)
    return freqs


def _rotate_half(x):
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


@autocast(enabled=False)
def _apply_rotary_emb(freqs, t, start_index=0, scale=1.0, seq_dim=-2, inverse=False):
    """
    Apply rotary positional embeddings to input tensor.

    Args:
        freqs: Frequency tensor
        t: Input tensor
        start_index: Start index for rotation
        scale: Scaling factor
        seq_dim: Sequence dimension
        inverse: If True, apply inverse rotation (negates sine component)

    Returns:
        Rotated tensor
    """
    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        freqs = freqs[-seq_len:].to(t)

    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim

    assert rot_dim <= t.shape[-1], (
        f"feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}"
    )

    t_left, t, t_right = (
        t[..., :start_index],
        t[..., start_index:end_index],
        t[..., end_index:],
    )

    if not inverse:
        # Forward rotation: t' = t * cos(θ) + rotate_half(t) * sin(θ)
        t = (t * freqs.cos() * scale) + (_rotate_half(t) * freqs.sin() * scale)
    else:
        # Inverse rotation: t' = t * cos(θ) - rotate_half(t) * sin(θ)
        t = (t * freqs.cos() * scale) - (_rotate_half(t) * freqs.sin() * scale)

    return torch.cat((t_left, t, t_right), dim=-1)


def _invert_SE3(transforms: torch.Tensor) -> torch.Tensor:
    """Invert a 4x4 SE(3) matrix."""
    assert transforms.shape[-2:] == (4, 4)
    Rinv = transforms[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(transforms)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, transforms[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_K(Ks: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 matrices to homogeneous 4x4 matrices."""
    assert Ks.shape[-2:] == (3, 3)
    out = torch.zeros(Ks.shape[:-2] + (4, 4), device=Ks.device)
    out[..., :3, :3] = Ks
    out[..., 3, 3] = 1.0
    return out


def _invert_K(Ks: torch.Tensor) -> torch.Tensor:
    """Invert 3x3 intrinsics matrices. Assumes no skew."""
    assert Ks.shape[-2:] == (3, 3)

    fx = Ks[..., 0, 0]
    fy = Ks[..., 1, 1]

    out = torch.zeros_like(Ks)
    out[..., 0, 0] = 1.0 / fx
    out[..., 1, 1] = 1.0 / fy
    out[..., 0, 2] = -Ks[..., 0, 2] / fx
    out[..., 1, 2] = -Ks[..., 1, 2] / fy
    out[..., 2, 2] = 1.0

    return out


@autocast(enabled=False)
def _compute_projective_matrices(
    E: torch.Tensor, K: torch.Tensor, img_size: torch.Tensor
) -> torch.Tensor:
    # Cast to float32 for numerical stability
    E = E.float()
    K = K.float()
    img_size = img_size.float()

    # Normalize intrinsics
    img_width, img_height = img_size.unbind(-1)

    K_norm = torch.zeros_like(K)
    K_norm[..., 0, 0] = K[..., 0, 0] / img_width
    K_norm[..., 1, 1] = K[..., 1, 1] / img_height
    K_norm[..., 0, 2] = K[..., 0, 2] / img_width - 0.5
    K_norm[..., 1, 2] = K[..., 1, 2] / img_height - 0.5
    K_norm[..., 2, 2] = 1.0

    # P = K * [R|t] -> (..., 4, 4) * (..., 4, 4)
    E_h = torch.zeros(E.shape[:-2] + (4, 4), device=E.device, dtype=E.dtype)
    E_h[..., :3, :4] = E
    E_h[..., 3, 3] = 1.0

    P = einsum(_lift_K(K_norm), E_h, "... i j, ... j k->... i k")
    P_T = P.transpose(-1, -2)
    P_inv = einsum(
        _invert_SE3(E_h), _lift_K(_invert_K(K_norm)), "... i j, ... j k->... i k"
    )

    return P, P_T, P_inv


class MVRoPE(nn.Module):
    """Multi-View Rotary Positional Encoding module (without attention).

    This module provides the positional encoding logic for multi-view temporal data,
    combining PRoPE (camera-aware) and RoPE (temporal) encodings. It can be used
    in both self-attention and cross-attention scenarios.

    The encoding splits each head dimension in half:
    - First half: PRoPE (Projective Positional Encoding) for camera geometry
    - Second half: RoPE (Rotary Positional Encoding) for temporal modeling

    Args:
        head_dim: Dimension per attention head (must be divisible by 8)
    """

    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

        # Validate dimension constraints
        assert head_dim % 8 == 0, (
            f"head_dim ({head_dim}) must be divisible by 8 for PRoPE encoding."
        )

        # Pre-cache the RoPE frequency encoding for temporal dimension
        rope_encoding = _get_rope_encoding(head_dim // 2)
        self.register_buffer("rope_encoding", rope_encoding, False)

    def apply_to_q(
        self, q: torch.Tensor, projective_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Apply positional encoding to queries.

        Args:
            q: Query tensor of shape (P, H, C, L, D) where D = head_dim
            projective_matrix: P^T matrix of shape (P, C, 4, 4)

        Returns:
            Encoded queries of same shape
        """
        P, H, C, L, D = q.shape

        # Split: first half (PRoPE), second half (RoPE)
        q_cam_part = q[..., : self.head_dim // 2]
        q_temp_part = q[..., self.head_dim // 2 :]

        # Apply RoPE to temporal part
        q_rope = _apply_rotary_emb(self.rope_encoding[:L], q_temp_part, seq_dim=-2)

        # Validate dimension for PRoPE
        assert (D // 2) % 4 == 0, (
            f"D//2 must be divisible by 4 for PRoPE, got D//2={D // 2}"
        )

        # Apply PRoPE to camera part
        # Note: projective_matrix has shape (P, L, C, 4, 4) with temporal dimension
        q_prope = einsum(
            projective_matrix,
            rearrange(q_cam_part, "p h c l (d4 i) -> p h c l d4 i", i=4),
            "p l c i j, p h c l d4 j -> p h c l d4 i",
        )

        q_prope = rearrange(q_prope, "p h c l d4 i -> p h c l (d4 i)")

        # Combine PRoPE and RoPE
        q_combined = torch.cat([q_prope, q_rope], dim=-1)

        return q_combined

    def apply_to_kv(
        self, kv: torch.Tensor, projective_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Apply positional encoding to keys or values.

        Args:
            kv: Key/Value tensor of shape (P, H, C, L, D) where D = head_dim
            projective_matrix: P^(-1) matrix of shape (P, C, 4, 4)

        Returns:
            Encoded tensor of same shape
        """
        P, H, C, L, D = kv.shape

        # Split: first half (PRoPE), second half (RoPE)
        kv_cam_part = kv[..., : self.head_dim // 2]
        kv_temp_part = kv[..., self.head_dim // 2 :]

        # Apply RoPE to temporal part
        kv_rope = _apply_rotary_emb(self.rope_encoding[:L], kv_temp_part, seq_dim=-2)

        # Apply PRoPE to camera part
        # Note: projective_matrix has shape (P, L, C, 4, 4) with temporal dimension
        kv_prope = einsum(
            projective_matrix,
            rearrange(kv_cam_part, "p h c l (d4 i) -> p h c l d4 i", i=4),
            "p l c i j, p h c l d4 j -> p h c l d4 i",
        )

        kv_prope = rearrange(kv_prope, "p h c l d4 i -> p h c l (d4 i)")

        # Combine PRoPE and RoPE
        kv_combined = torch.cat([kv_prope, kv_rope], dim=-1)

        return kv_combined

    def apply_to_o(
        self, o: torch.Tensor, projective_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Apply inverse positional encoding to attention output.

        Args:
            o: Output tensor of shape (P, H, C, L, D) where D = head_dim
            projective_matrix: P matrix of shape (P, C, 4, 4)

        Returns:
            Decoded tensor of same shape
        """
        P, H, C, L, D = o.shape

        # Split: first half (PRoPE), second half (RoPE)
        o_cam_part = o[..., : self.head_dim // 2]
        o_temp_part = o[..., self.head_dim // 2 :]

        # Apply inverse temporal RoPE
        o_rope = _apply_rotary_emb(
            self.rope_encoding[:L], o_temp_part, seq_dim=-2, inverse=True
        )

        # Apply inverse PRoPE
        # Note: projective_matrix has shape (P, L, C, 4, 4) with temporal dimension
        o_prope = einsum(
            projective_matrix,
            rearrange(o_cam_part, "p h c l (d4 i) -> p h c l d4 i", i=4),
            "p l c i j, p h c l d4 j -> p h c l d4 i",
        )

        o_prope = rearrange(o_prope, "p h c l d4 i -> p h c l (d4 i)")

        # Combine PRoPE and RoPE
        o_combined = torch.cat([o_prope, o_rope], dim=-1)

        return o_combined


class MVRoPEAttention(nn.Module):
    """Multi-View Rotary Positional Encoding for Multi-Head Attention.

    This combines MVRoPE positional encoding with multi-head attention,
    providing a complete self-attention or cross-attention layer with
    multi-view temporal positional encoding.
    """

    def __init__(self, latent_dim: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.latent_dim = latent_dim
        self.head_dim = latent_dim // n_heads

        # Validate dimension constraints
        assert latent_dim % n_heads == 0, (
            f"latent_dim ({latent_dim}) must be divisible by n_heads ({n_heads})"
        )
        assert self.head_dim % 8 == 0, (
            f"head_dim ({self.head_dim}) must be divisible by 8 for PRoPE encoding. "
            f"Choose latent_dim and n_heads such that latent_dim // n_heads is divisible by 8."
        )

        self.query = nn.Linear(self.latent_dim, self.latent_dim)
        self.key = nn.Linear(self.latent_dim, self.latent_dim)
        self.value = nn.Linear(self.latent_dim, self.latent_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_fc = nn.Linear(self.latent_dim, self.latent_dim)

        # Use the standalone MVRoPE module
        self.mvrope = MVRoPE(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
        context: torch.Tensor = None,
        attn_mask: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Apply multi-view temporal positional encoding and compute attention.

        Args:
            x: Input tensor of shape (N, L, C, D)
            E: Camera extrinsics of shape (N, C, 3, 4)
            K: Camera intrinsics of shape (N, C, 3, 3)
            img_size: Image size tensor of shape (N, C, 2)
            context: Optional context tensor of shape (N, L, C, D) for cross-attention
            attn_mask: Optional attention mask of shape (C*L, C*L) or broadcastable
            key_padding_mask: Optional padding mask (currently not implemented)

        Returns:
            Attention output of shape (N, L, C, D)
        """
        N, L, C, D = x.shape

        assert D == self.latent_dim
        assert E.shape == (N, C, 3, 4)
        assert K.shape == (N, C, 3, 3)

        # If context is provided, use it for keys and values (cross-attention)
        if context is not None:
            q = self.query(x)
            k, v = self.key(context), self.value(context)
        else:
            # Self-attention
            q, k, v = self.query(x), self.key(x), self.value(x)

        # Reshape to multi-head: (N, L, C, D) -> (N, H, C, L, Dh)
        q = q.reshape(N, L, C, self.n_heads, -1).transpose(1, 3)
        k = k.reshape(N, L, C, self.n_heads, -1).transpose(1, 3)
        v = v.reshape(N, L, C, self.n_heads, -1).transpose(1, 3)

        N, H, C, L, Dh = q.shape
        assert Dh == self.head_dim

        # Prepare projective matrices
        P, P_T, P_inv = _compute_projective_matrices(E, K, img_size)

        # Apply MVRoPE positional encodings
        q_encoded = self.mvrope.apply_to_q(q, P_T)
        k_encoded = self.mvrope.apply_to_kv(k, P_inv)
        v_encoded = self.mvrope.apply_to_kv(v, P_inv)

        # Reshape for attention: (N, H, C, L, D) -> (N*H, C*L, D)
        # This fuses temporal and camera dimensions, allowing attention across both
        q_flat = rearrange(q_encoded, "n h c l d -> (n h) (c l) d")
        k_flat = rearrange(k_encoded, "n h c l d -> (n h) (c l) d")
        v_flat = rearrange(v_encoded, "n h c l d -> (n h) (c l) d")

        # Compute attention across fused camera-temporal dimension
        out_flat = F.scaled_dot_product_attention(
            q_flat, k_flat, v_flat, attn_mask=attn_mask
        )

        # Reshape back: (N*H, C*L, D) -> (N, H, C, L, D)
        out = rearrange(out_flat, "(n h) (c l) d -> n h c l d", n=N, h=H, c=C, l=L)

        # Apply inverse encoding
        out = self.mvrope.apply_to_o(out, P)

        # Combine heads and project
        out = rearrange(out, "n h c l d -> n l c (h d)")
        out = self.out_fc(out)

        return out
