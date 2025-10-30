import math

import torch
import torch.nn as nn
from einops import einsum
from timm.models.vision_transformer import Mlp

from src.models.encoding.rope import ROPE


class RoPEAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.rope = ROPE(self.head_dim, max_seq_len=4096)

        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        """
        Compute multi-head self-attention with rotary positional embeddings and optional masking.

        Args:
            x (torch.Tensor): Input tensor of shape (P, L, C, D),
                where P is batch size, L is sequence length,
                C is number of cameras, and D is the embedding dimension.
            attn_mask (torch.Tensor, optional): Attention mask of shape (L, L).
                True values indicate positions to be masked (no attention).
            key_padding_mask (torch.Tensor, optional): Padding mask of shape (P, L, C).
                True values indicate tokens to be masked out per batch element.

        Returns:
            torch.Tensor: Output tensor of shape (P, L, C), the attended features
            after combining heads and applying a final linear projection.
        """

        P, L, C, _ = x.shape
        xq, xk, xv = self.query(x), self.key(x), self.value(x)

        xq = xq.reshape(P, L, C, self.num_heads, -1).transpose(1, 3)
        xk = xk.reshape(P, L, C, self.num_heads, -1).transpose(1, 3)
        xv = xv.reshape(P, L, C, self.num_heads, -1).transpose(1, 3)

        xq = self.rope.rotate_queries_or_keys(xq)  # P, N, C, L, D
        xk = self.rope.rotate_queries_or_keys(xk)  # P, N, C, L, D

        attn_score = einsum(xq, xk, "p n c i d, p n c j d -> p n c i j") / math.sqrt(
            self.head_dim
        )

        if attn_mask is not None:
            attn_mask = attn_mask.reshape(1, 1, 1, L, L).expand(
                P, self.num_heads, C, -1, -1
            )
            attn_score = attn_score.masked_fill(attn_mask, float("-inf"))

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.reshape(P, 1, C, 1, L).expand(
                -1, self.num_heads, -1, L, -1
            )
            attn_score = attn_score.masked_fill(key_padding_mask, float("-inf"))

        attn_score = torch.softmax(attn_score, dim=-1)
        attn_score = self.dropout(attn_score)
        output = einsum(
            attn_score, xv, "p n c i j, p n c j d -> p n c i d"
        )  # P, N, C, L, D
        output = output.transpose(1, 3).reshape(P, L, C, -1)
        output = self.proj(output)  # P, L, C, D
        return output


class EncoderRoPEBlock(nn.Module):
    def __init__(
        self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.1, **block_kwargs
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        self.attn = RoPEAttention(hidden_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=True, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=dropout,
        )

        self.gate_msa = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.gate_mlp = nn.Parameter(torch.zeros(1, 1, hidden_size))

        # Zero-out adaLN modulation layers
        nn.init.constant_(self.gate_msa, 0)
        nn.init.constant_(self.gate_mlp, 0)

    def forward(self, x, attn_mask=None, tgt_key_padding_mask=None):
        x = x + self.gate_msa * self._sa_block(
            self.norm1(x), attn_mask=attn_mask, key_padding_mask=tgt_key_padding_mask
        )
        x = x + self.gate_mlp * self.mlp(self.norm2(x))
        return x

    def _sa_block(self, x, attn_mask=None, key_padding_mask=None):
        # x: (B, L, C)
        x = self.attn(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        return x
