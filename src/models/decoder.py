"""Cross-attention decoder using Multi-View Rotary Positional Encoding.

This decoder layer uses the same attention mechanism as MVRoPEAttention,
combining PRoPE (camera-aware) and RoPE (temporal) positional encodings
for multi-view temporal human mesh recovery.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp

from src.models.encoding.mvrope import MVRoPE, _compute_projective_matrices


class MVRoPEDecoderLayer(nn.Module):
    """Cross-attention decoder layer with MVRoPE positional encoding.

    This layer implements a Transformer decoder block with:
    1. Self-attention on query tokens (with MVRoPE)
    2. Cross-attention: queries attend to context keys/values (with MVRoPE)
    3. Feed-forward network (MLP)

    The attention mechanism follows MVRoPEAttention, using:
    - PRoPE (Projective Positional Encoding) for camera geometry
    - RoPE (Rotary Positional Encoding) for temporal modeling

    Args:
        token_dim: Dimension of query tokens
        context_dim: Dimension of context (keys/values) tokens
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to token dimension
        dropout: Dropout probability
        drop_path: Stochastic depth probability
    """

    def __init__(
        self,
        token_dim: int = 512,
        context_dim: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ):
        super().__init__()

        self.token_dim = token_dim
        self.context_dim = context_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads

        # Validate dimension constraints
        assert token_dim % num_heads == 0, (
            f"token_dim ({token_dim}) must be divisible by num_heads ({num_heads})"
        )
        assert self.head_dim % 8 == 0, (
            f"head_dim ({self.head_dim}) must be divisible by 8 for MVRoPE encoding"
        )

        # MVRoPE positional encoding
        self.mvrope = MVRoPE(self.head_dim)

        # Layer norms
        self.norm1 = nn.LayerNorm(token_dim, eps=1e-6)
        self.norm2_q = nn.LayerNorm(token_dim, eps=1e-6)
        self.norm2_kv = nn.LayerNorm(context_dim, eps=1e-6)
        self.norm3 = nn.LayerNorm(token_dim, eps=1e-6)

        # Self-attention projections
        self.self_q = nn.Linear(token_dim, token_dim)
        self.self_k = nn.Linear(token_dim, token_dim)
        self.self_v = nn.Linear(token_dim, token_dim)
        self.self_out = nn.Linear(token_dim, token_dim)

        # Cross-attention projections
        self.cross_q = nn.Linear(token_dim, token_dim)
        self.cross_k = nn.Linear(context_dim, token_dim)
        self.cross_v = nn.Linear(context_dim, token_dim)
        self.cross_out = nn.Linear(token_dim, token_dim)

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

    def self_attention_with_mvrope(
        self,
        x: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Self-attention with MVRoPE positional encoding.

        Args:
            x: Input tensor of shape (N, L, C, D)
            E: Camera extrinsics of shape (N, C, 3, 4)
            K: Camera intrinsics of shape (N, C, 3, 3)
            img_size: Image size of shape (N, C, 2)
            attn_mask: Optional attention mask

        Returns:
            Output tensor of shape (N, L, C, D)
        """
        N, L, C, D = x.shape

        # Project to Q, K, V
        q = self.self_q(x)
        k = self.self_k(x)
        v = self.self_v(x)

        # Reshape to multi-head: (N, L, C, D) -> (N, H, C, L, Dh)
        q = q.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)
        k = k.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)
        v = v.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)

        # Compute projective matrices
        P, P_T, P_inv = _compute_projective_matrices(E, K, img_size)

        # Apply MVRoPE positional encodings
        q_encoded = self.mvrope.apply_to_q(q, P_T)
        k_encoded = self.mvrope.apply_to_kv(k, P_inv)
        v_encoded = self.mvrope.apply_to_kv(v, P_inv)

        # Reshape for attention: (N, H, C, L, Dh) -> (N*H, C*L, Dh)
        q_flat = rearrange(q_encoded, "n h c l d -> (n h) (c l) d")
        k_flat = rearrange(k_encoded, "n h c l d -> (n h) (c l) d")
        v_flat = rearrange(v_encoded, "n h c l d -> (n h) (c l) d")

        # Compute scaled dot-product attention
        out_flat = F.scaled_dot_product_attention(
            q_flat, k_flat, v_flat, attn_mask=attn_mask, dropout_p=0.0
        )

        # Reshape back: (N*H, C*L, Dh) -> (N, H, C, L, Dh)
        out = rearrange(
            out_flat, "(n h) (c l) d -> n h c l d", n=N, h=self.num_heads, c=C, l=L
        )

        # Apply inverse MVRoPE encoding
        out = self.mvrope.apply_to_o(out, P)

        # Combine heads and project: (N, H, C, L, Dh) -> (N, L, C, D)
        out = rearrange(out, "n h c l d -> n l c (h d)")
        out = self.self_out(out)

        return out

    def cross_attention_with_mvrope(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Cross-attention with MVRoPE positional encoding.

        Args:
            queries: Query tensor of shape (N, L, C, D)
            context: Context tensor of shape (N, L, C, D_ctx)
            E: Camera extrinsics of shape (N, C, 3, 4)
            K: Camera intrinsics of shape (N, C, 3, 3)
            img_size: Image size of shape (N, C, 2)
            attn_mask: Optional attention mask

        Returns:
            Output tensor of shape (N, L, C, D)
        """
        N, L, C, D = queries.shape

        # Project queries, keys, values
        q = self.cross_q(queries)  # (N, L, C, D)
        k = self.cross_k(context)  # (N, L, C, D)
        v = self.cross_v(context)  # (N, L, C, D)

        # Reshape to multi-head: (N, L, C, D) -> (N, H, C, L, Dh)
        q = q.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)
        k = k.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)
        v = v.reshape(N, L, C, self.num_heads, -1).transpose(1, 3)

        # Compute projective matrices
        P, P_T, P_inv = _compute_projective_matrices(E, K, img_size)

        # Apply MVRoPE positional encodings
        q_encoded = self.mvrope.apply_to_q(q, P_T)
        k_encoded = self.mvrope.apply_to_kv(k, P_inv)
        v_encoded = self.mvrope.apply_to_kv(v, P_inv)

        # Reshape for attention: (N, H, C, L, Dh) -> (N*H, C*L, Dh)
        q_flat = rearrange(q_encoded, "n h c l d -> (n h) (c l) d")
        k_flat = rearrange(k_encoded, "n h c l d -> (n h) (c l) d")
        v_flat = rearrange(v_encoded, "n h c l d -> (n h) (c l) d")

        # Compute scaled dot-product attention
        out_flat = F.scaled_dot_product_attention(
            q_flat, k_flat, v_flat, attn_mask=attn_mask, dropout_p=0.0
        )

        # Reshape back: (N*H, C*L, Dh) -> (N, H, C, L, Dh)
        out = rearrange(
            out_flat, "(n h) (c l) d -> n h c l d", n=N, h=self.num_heads, c=C, l=L
        )

        # Apply inverse MVRoPE encoding
        out = self.mvrope.apply_to_o(out, P)

        # Combine heads and project: (N, H, C, L, Dh) -> (N, L, C, D)
        out = rearrange(out, "n h c l d -> n l c (h d)")
        out = self.cross_out(out)

        return out

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
        self_attn_mask: torch.Tensor = None,
        cross_attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass through the decoder layer.

        Args:
            queries: Query tokens of shape (N, L, C, D)
            context: Context tokens of shape (N, L, C, D_ctx)
            E: Camera extrinsics of shape (N, C, 3, 4)
            K: Camera intrinsics of shape (N, C, 3, 3)
            img_size: Image size of shape (N, C, 2)
            self_attn_mask: Optional mask for self-attention
            cross_attn_mask: Optional mask for cross-attention

        Returns:
            Updated query tokens of shape (N, L, C, D)
        """
        # 1. Self-attention with residual connection
        queries_norm = self.norm1(queries)
        self_attn_out = self.self_attention_with_mvrope(
            queries_norm, E, K, img_size, self_attn_mask
        )
        queries = queries + self.drop_path(self.dropout(self_attn_out))

        # 2. Cross-attention with residual connection
        queries_norm = self.norm2_q(queries)
        context_norm = self.norm2_kv(context)
        cross_attn_out = self.cross_attention_with_mvrope(
            queries_norm, context_norm, E, K, img_size, cross_attn_mask
        )
        queries = queries + self.drop_path(self.dropout(cross_attn_out))

        # 3. Feed-forward network with residual connection
        queries_norm = self.norm3(queries)
        mlp_out = self.mlp(queries_norm)
        queries = queries + self.drop_path(self.dropout(mlp_out))

        return queries


class MVRoPEDecoder(nn.Module):
    """Multi-layer cross-attention decoder with MVRoPE positional encoding.

    Stack of MVRoPEDecoderLayer modules for iterative refinement of query tokens
    by attending to context with multi-view temporal positional encoding.

    Args:
        num_layers: Number of decoder layers
        token_dim: Dimension of query tokens
        context_dim: Dimension of context tokens
        num_heads: Number of attention heads
        mlp_ratio: Ratio of MLP hidden dimension to token dimension
        dropout: Dropout probability
        drop_path_rate: Maximum stochastic depth rate (linearly decayed)
    """

    def __init__(
        self,
        num_layers: int = 6,
        token_dim: int = 512,
        context_dim: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]

        # Stack of decoder layers
        self.layers = nn.ModuleList(
            [
                MVRoPEDecoderLayer(
                    token_dim=token_dim,
                    context_dim=context_dim,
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
        queries: torch.Tensor,
        context: torch.Tensor,
        E: torch.Tensor,
        K: torch.Tensor,
        img_size: torch.Tensor,
        self_attn_mask: torch.Tensor = None,
        cross_attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass through all decoder layers.

        Args:
            queries: Query tokens of shape (N, L, C, D)
            context: Context tokens of shape (N, L, C, D_ctx)
            E: Camera extrinsics of shape (N, C, 3, 4)
            K: Camera intrinsics of shape (N, C, 3, 3)
            img_size: Image size of shape (N, C, 2)
            self_attn_mask: Optional mask for self-attention
            cross_attn_mask: Optional mask for cross-attention

        Returns:
            Updated query tokens of shape (N, L, C, D)
        """
        for layer in self.layers:
            queries = layer(
                queries, context, E, K, img_size, self_attn_mask, cross_attn_mask
            )

        queries = self.norm(queries)

        return queries
