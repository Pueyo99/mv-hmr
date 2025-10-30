from functools import partial

import torch
import torch.nn as nn
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp

from src.models.encoding.mvrope import MVRoPE


class TemporalAttnBlock(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        n_heads: int,
        mlp_ratio: int = 4,
        dropout: float = 0.1,
        drop_path: float = 0.1,
        use_gating: bool = True,
        gate_init_value: float = 0.0,
    ):
        """
        Temporal attention block with MVRoPE positional encoding.

        Args:
            latent_dim: Dimension of the latent features
            n_heads: Number of attention heads
            mlp_ratio: Ratio of MLP hidden dimension to latent dimension
            dropout: Dropout probability
            drop_path: Stochastic depth drop probability
            use_gating: Whether to use learnable gating for residual connections
            gate_init_value: Initial value for gates (1.0 = standard residual)
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(latent_dim, elementwise_affine=True, eps=1e-6)
        self.attn = MVRoPE(latent_dim, n_heads, dropout)
        self.norm2 = nn.LayerNorm(latent_dim, elementwise_affine=True, eps=1e-6)

        mlp_hidden_dim = int(latent_dim * mlp_ratio)
        approx_gelu = partial(nn.GELU, approximate="tanh")
        self.mlp = Mlp(
            in_features=latent_dim,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=dropout,
        )

        # Stochastic depth for regularization
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        # Optional learnable gating for residual connections
        if use_gating:
            self.gate_msa = nn.Parameter(torch.ones(1) * gate_init_value)
            self.gate_mlp = nn.Parameter(torch.ones(1) * gate_init_value)
        else:
            # Use standard residual connections (no learnable gating)
            self.register_buffer("gate_msa", torch.ones(1))
            self.register_buffer("gate_mlp", torch.ones(1))

    def forward(self, x, E, K, img_size, attn_mask=None, tgt_key_padding_mask=None):
        """
        Forward pass for temporal attention block.

        Args:
            x: Input tensor of shape (P, L, C, D)
            E: Camera extrinsics of shape (P, C, 3, 4)
            K: Camera intrinsics of shape (P, C, 3, 3)
            img_size: Image size tensor of shape (P, C, 2)
            attn_mask: Optional attention mask
            tgt_key_padding_mask: Optional padding mask

        Returns:
            Output tensor of shape (P, L, C, D)
        """
        # Pre-norm attention with gated residual and stochastic depth
        x = x + self.drop_path(
            self.gate_msa
            * self.attn(
                self.norm1(x),
                E,
                K,
                img_size,
                attn_mask=attn_mask,
                key_padding_mask=tgt_key_padding_mask,
            )
        )

        # Pre-norm MLP with gated residual and stochastic depth
        x = x + self.drop_path(self.gate_mlp * self.mlp(self.norm2(x)))

        return x
