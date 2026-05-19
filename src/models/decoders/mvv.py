"""Option B: MultiView Scan Decoder - domain-specific scanning for multi-view video.

Instead of the generic row/col 4-directional scan of SS2D, this decoder uses
traversal patterns designed specifically for multi-view video data (LxC grid):

    Scan 1: View-sweep - for each frame, scan all cameras, then next frame
            (f0c0, f0c1, ..., f0cC, f1c0, f1c1, ...) = standard row-major
    Scan 2: Temporal-sweep - for each camera, scan all frames, then next camera
            (c0f0, c0f1, ..., c0fL, c1f0, ...) = column-major
    Scan 3: Zigzag temporal - camera 0 forward -> camera 1 backward -> ...
            Captures transitions between viewpoints with alternating time direction
    Scan 4: Reverse of scan 1

Architecture per layer:
    1. SS2D with custom multi-view scanning patterns
    2. Feed-forward MLP

Note: There are no multi-person interactions in this decoder. The people dimension (P)
is processed independently in the batch dimension.
"""

import math
import torch
import torch.nn as nn
from einops import rearrange, repeat
from timm.models.layers import DropPath
from timm.models.vision_transformer import Mlp


from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


def _selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
    if B.dim() == 3:
        B = B.unsqueeze(1)
        C = C.unsqueeze(1)
    return selective_scan_fn(
        u, delta, A, B, C, D, delta_bias=delta_bias, delta_softplus=delta_softplus
    )


# ============================================================================
# CrossScan / CrossMerge - Multi-View domain-specific patterns
# ============================================================================


class CrossScan_MVV(torch.autograd.Function):
    """Multi-view specific scanning patterns for the LxC (frames x views) grid.

    4 scan patterns:
        0: View-sweep forward  (row-major: f0c0, f0c1, ..., f1c0, ...)
        1: Temporal-sweep forward (col-major: c0f0, c0f1, ..., c1f0, ...)
        2: Zigzag temporal (cam0 fwd, cam1 bwd, cam2 fwd, ...)
        3: View-sweep backward (reverse of pattern 0)
    """

    @staticmethod
    def forward(ctx, x):
        # x: (P, D, L, C) where P=people, L=frames, C=camera views
        P, D, L, C = x.shape
        ctx.shape = (P, D, L, C)
        S = L * C  # total sequence length
        xs = x.new_empty((P, 4, D, S))

        # Pattern 0: View-sweep - row-major (frame-first, then cameras)
        xs[:, 0] = x.flatten(2, 3)  # (f0c0, f0c1, ..., f0cC, f1c0, ...)

        # Pattern 1: Temporal-sweep - col-major (camera-first, then frames)
        xs[:, 1] = x.transpose(2, 3).flatten(2, 3)  # (c0f0, c0f1, ..., c0fL, c1f0, ...)

        # Pattern 2: Zigzag - even cameras forward, odd cameras backward in time
        x_zigzag = x.clone()
        x_zigzag[:, :, :, 1::2] = x[:, :, :, 1::2].flip(
            dims=[2]
        )  # flip time for odd cams
        xs[:, 2] = x_zigzag.transpose(2, 3).flatten(2, 3)  # col-major of zigzag

        # Pattern 3: Reverse of view-sweep
        xs[:, 3] = torch.flip(xs[:, 0], dims=[-1])

        return xs

    @staticmethod
    def backward(ctx, ys):
        P, D, L, C = ctx.shape
        S = L * C

        # Gradient for pattern 3 (reverse of pattern 0)
        grad_3 = torch.flip(ys[:, 3], dims=[-1])

        # Gradient for pattern 0 (view-sweep)
        grad_0 = ys[:, 0]

        # Gradient for pattern 1 (temporal-sweep: col-major)
        grad_1_flat = ys[:, 1]
        grad_1 = (
            grad_1_flat.view(P, -1, C, L).transpose(2, 3).contiguous().view(P, -1, S)
        )

        # Gradient for pattern 2 (zigzag: need to un-flip odd cameras)
        grad_2_col = ys[:, 2].view(P, -1, C, L)  # (P, D, C, L) col-major
        grad_2 = grad_2_col.transpose(2, 3).contiguous()  # (P, D, L, C)
        grad_2[:, :, :, 1::2] = grad_2[:, :, :, 1::2].flip(dims=[2])  # un-flip odd cams
        grad_2 = grad_2.view(P, -1, S)

        y = (grad_0 + grad_1 + grad_2 + grad_3).view(P, -1, L, C)
        return y


class CrossMerge_MVV(torch.autograd.Function):
    """Merge outputs from 4 multi-view scan patterns."""

    @staticmethod
    def forward(ctx, ys):
        # ys: (P, K=4, D, L, C)
        P, K, D, L, C = ys.shape
        ctx.shape = (P, D, L, C)
        S = L * C
        ys_flat = ys.view(P, K, D, S)

        # Pattern 0: view-sweep - already in row-major
        y0 = ys_flat[:, 0]

        # Pattern 1: temporal-sweep - convert from col-major to row-major
        y1 = ys_flat[:, 1].view(P, D, C, L).transpose(2, 3).contiguous().view(P, D, S)

        # Pattern 2: zigzag - convert from zigzag col-major
        y2_col = ys_flat[:, 2].view(P, D, C, L)
        y2 = y2_col.transpose(2, 3).contiguous().clone()  # (P, D, L, C)
        y2[:, :, :, 1::2] = y2[:, :, :, 1::2].flip(dims=[2])  # un-flip odd cams
        y2 = y2.view(P, D, S)

        # Pattern 3: reverse of view-sweep
        y3 = torch.flip(ys_flat[:, 3], dims=[-1])

        y = y0 + y1 + y2 + y3
        return y

    @staticmethod
    def backward(ctx, x):
        P, D, L, C = ctx.shape
        S = L * C

        xs = x.new_empty((P, 4, D, S))

        # Pattern 0: view-sweep (row-major)
        xs[:, 0] = x.view(P, D, S)

        # Pattern 1: temporal-sweep (col-major)
        xs[:, 1] = x.view(P, D, L, C).transpose(2, 3).flatten(2, 3)

        # Pattern 2: zigzag
        x_lc = x.view(P, D, L, C).clone()
        x_lc[:, :, :, 1::2] = x_lc[:, :, :, 1::2].flip(dims=[2])
        xs[:, 2] = x_lc.transpose(2, 3).flatten(2, 3)

        # Pattern 3: reverse of view-sweep
        xs[:, 3] = torch.flip(x.view(P, D, S), dims=[-1])

        return xs.view(P, 4, D, L, C)


# ============================================================================
# SS2D with Multi-View Scanning
# ============================================================================


class SS2D_MVV(nn.Module):
    """SS2D with multi-view specific scanning patterns.

    Same gated SSM architecture as standard SS2D, but with domain-specific
    CrossScan/CrossMerge patterns for multi-view video.

    Input/output: (P, L, C, D) where P=people, L=frames, C=views.
    """

    def __init__(
        self,
        d_model: int = 512,
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        dt_rank: str = "auto",
        d_conv: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        d_inner = int(ssm_ratio * d_model)
        self.d_inner = d_inner
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        k_group = 4

        # In-projection: SSM path + gate
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        self.act = nn.SiLU()

        # Depthwise 2D conv
        self.conv2d = nn.Conv2d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding="same",
            groups=d_inner,
            bias=True,
        )

        # x_proj per direction
        self.x_proj_weight = nn.Parameter(
            torch.randn(k_group, self.dt_rank + d_state * 2, d_inner) * 0.02
        )

        # dt projection
        dt_init_std = self.dt_rank**-0.5
        dt_projs = [nn.Linear(self.dt_rank, d_inner, bias=True) for _ in range(k_group)]
        for p in dt_projs:
            nn.init.uniform_(p.weight, -dt_init_std, dt_init_std)
            dt = torch.exp(
                torch.rand(d_inner) * (math.log(0.1) - math.log(0.001))
                + math.log(0.001)
            )
            with torch.no_grad():
                p.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_projs_weight = nn.Parameter(torch.stack([p.weight for p in dt_projs]))
        self.dt_projs_bias = nn.Parameter(torch.stack([p.bias for p in dt_projs]))

        # A, D
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32), "n -> d n", d=d_inner
        )
        self.A_logs = nn.Parameter(torch.log(A).repeat(k_group, 1))
        self.A_logs._no_weight_decay = True
        self.Ds = nn.Parameter(torch.ones(k_group * d_inner))
        self.Ds._no_weight_decay = True

        # Output
        self.out_norm = nn.LayerNorm(d_inner)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def _forward_core(self, x: torch.Tensor, conf_score: torch.Tensor = None) -> torch.Tensor:
        """MultiView CrossScan -> SelectiveScan -> CrossMerge -> Norm.

        x: (P, d_inner, L, C) -> (P, L, C, d_inner)
        conf_score: optional (P, L, C) in [0, 1] — scales the SSM B matrix to
            down-weight low-confidence positions when writing into the hidden state.
        """
        P, D, L, C = x.shape
        N = self.d_state
        K = 4
        R = self.dt_rank
        S = L * C

        # 1. Multi-view CrossScan
        xs = CrossScan_MVV.apply(x)  # (P, K, D, S)

        # 2. Project to (dt, B_ssm, C_ssm) per direction
        x_dbl = torch.einsum("p k d l, k c d -> p k c l", xs, self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
        dts = torch.einsum("p k r l, k d r -> p k d l", dts, self.dt_projs_weight)

        # 3. Flatten K into D for batched selective scan
        xs_flat = xs.contiguous().view(P, -1, S)
        dts_flat = dts.contiguous().view(P, -1, S)
        As = -torch.exp(self.A_logs.float())
        Bs = Bs.contiguous()
        Cs = Cs.contiguous()
        Ds = self.Ds.float()
        delta_bias = self.dt_projs_bias.view(-1).float()

        # 4. Confidence-modulated B matrix:
        # Scale how strongly each (frame, camera) position writes into the hidden
        # state. Low-confidence positions contribute less to state updates while
        # still passing information through the recurrent dynamics.
        if conf_score is not None:
            # conf_score: (P, L, C) -> flatten to (P, 1, 1, S) to broadcast over K and d_state
            # Cast to Bs dtype to avoid fp32/fp16 mismatch in the selective_scan CUDA kernel
            conf_flat = conf_score.reshape(P, L * C).view(P, 1, 1, S).to(Bs.dtype)
            Bs = Bs * conf_flat  # (P, K, d_state, S)

        # 5. Selective scan
        ys = _selective_scan(
            xs_flat,
            dts_flat,
            As,
            Bs,
            Cs,
            Ds,
            delta_bias=delta_bias,
            delta_softplus=True,
        ).view(P, K, -1, L, C)

        # 5. Multi-view CrossMerge
        y = CrossMerge_MVV.apply(ys)  # (P, D, S)

        # 6. Reshape, normalize
        y = y.view(P, D, L, C).permute(0, 2, 3, 1).contiguous()  # (P, L, C, d_inner)
        y = self.out_norm(y)
        return y

    def forward(self, x: torch.Tensor, conf_score: torch.Tensor = None) -> torch.Tensor:
        """x: (P, L, C, D) -> (P, L, C, D).

        conf_score: optional (P, L, C) keypoint confidence, forwarded to _forward_core.
        """
        x = self.in_proj(x)
        x, z = x.chunk(2, dim=-1)
        z = self.act(z)

        x = x.permute(0, 3, 1, 2).contiguous()  # (P, d_inner, L, C)
        x = self.conv2d(x)
        x = self.act(x)

        y = self._forward_core(x, conf_score=conf_score)  # (P, L, C, d_inner)
        y = y * z
        return self.dropout(self.out_proj(y))


# ============================================================================
# Decoder Layer and Decoder
# ============================================================================


class MVVScanDecoderLayer(nn.Module):
    """Layer: SS2D_MVV -> FFN."""

    def __init__(
        self,
        token_dim: int = 512,
        context_dim: int = 512,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        drop_path: float = 0.0,
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        d_conv: int = 3,
    ):
        super().__init__()

        # Norms
        self.norm_ss2d = nn.LayerNorm(token_dim, eps=1e-6)
        self.norm_ffn = nn.LayerNorm(token_dim, eps=1e-6)

        # SS2D with multi-view scanning
        self.ss2d = SS2D_MVV(
            d_model=token_dim,
            d_state=d_state,
            ssm_ratio=ssm_ratio,
            d_conv=d_conv,
            dropout=dropout,
        )

        # FFN
        self.mlp = Mlp(
            in_features=token_dim,
            hidden_features=int(token_dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=dropout,
        )

        self.dropout_layer = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, conf_score=None, **kwargs):
        # 1. SS2D with multi-view scanning
        x_norm = self.norm_ss2d(x)
        ss2d_out = self.ss2d(x_norm, conf_score=conf_score)
        x = x + self.drop_path(ss2d_out)

        # 2. FFN
        x_norm = self.norm_ffn(x)
        x = x + self.drop_path(self.dropout_layer(self.mlp(x_norm)))

        return x


class MVVScanDecoder(nn.Module):
    """Stack of MVVScanDecoderLayer with stochastic depth.

    Processes the fused input features (keypoints + camera parameters + image features)
    through multiple layers of multi-view specific sequence scanning.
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
        d_state: int = 16,
        ssm_ratio: float = 2.0,
        d_conv: int = 3,
    ):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, num_layers)]
        self.layers = nn.ModuleList(
            [
                MVVScanDecoderLayer(
                    token_dim=token_dim,
                    context_dim=context_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=dpr[i],
                    d_state=d_state,
                    ssm_ratio=ssm_ratio,
                    d_conv=d_conv,
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(token_dim, eps=1e-6)

    def forward(self, queries, context, conf_score=None, **kwargs):
        # Fuse queries (2D keypoints + CLIFF cam) and context (image features)
        # by simply adding them.
        x = queries + context
        for layer in self.layers:
            x = layer(x, conf_score=conf_score)
        return self.norm(x)
