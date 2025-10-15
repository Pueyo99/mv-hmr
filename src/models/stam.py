from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from einops import rearrange, repeat
from timm.models.vision_transformer import Mlp

from src.models.aggregate import (
    BetaAggregationAttention,
    BetaAggregationMeanPooling,
    BetaAggregationRNN,
)
from src.models.encoder import EncoderRoPEBlock
from src.models.spatial_attn import SpatialAttention
from src.utils.net import length_to_mask, zero_module


@dataclass
class MultiGVHMRConfig:
    """Configuration class for MultiGVHMR model.

    Args:
       output_dim (int): Dimension of the final output features (typically SMPL parameters).
           Default: 151.
       latent_dim (int): Hidden dimension of the transformer layers and internal representations.
           Default: 512.
       max_len (int): Maximum sequence length for temporal processing. Default: 120.
       attention_type (str): Type of attention mechanism to use. Options are "sequential" or "paralel".
           Default: "sequential".
       cliffcam_dim (int): Dimension of CLIFF camera conditioning features. Default: 3.
       imgseq_dim (int): Dimension of image sequence features from visual encoder. Default: 1024.
       temporal_layers (int): Number of transformer encoder layers for temporal modeling.
           Default: 12.
       num_heads (int): Number of attention heads in multi-head attention mechanisms.
           Default: 8.
       mlp_ratio (float): Ratio of MLP hidden dimension to embedding dimension in transformer
           blocks. Default: 4.0.
       attn_mean_seq (bool): Whether to apply attention pooling over sequence dimension.
           Default: False.
       spatial_layers (int): Number of spatial attention layers for cross-frame modeling.
           Default: 12.
       spatial_factor (float): Scaling factor for spatial attention mechanisms. Default: 4.0.
       pred_cam_dim (int): Dimension of predicted camera parameters output head. Default: 3.
       static_conf_dim (int): Dimension of static confidence prediction output head. Default: 6.
       dropout (float): Dropout probability applied throughout the network. Default: 0.1.
       avgbeta (bool): Whether to use averaged beta parameters for SMPL shape estimation.
           Default: True.
    """

    # Basic parameters
    pose_dim: int = 126  # 126 (21J x 6D)
    glob_dim: int = (
        15  # 6 (Global Orient Camera) + 6 (Global Orient GV) + 3 (Transl Vel)
    )
    betas_dim: int = 10
    latent_dim: int = 512
    max_len: int = 120
    attention_type: Literal["sequential", "paralel"] = "sequential"

    # Input dimensions
    cliffcam_dim: int = 3
    imgseq_dim: int = 1024

    # Temporal attention
    temporal_layers: int = 12
    num_heads: int = 8
    mlp_ratio: float = 4.0

    # Spatial attention
    spatial_layers: int = 12
    spatial_dim_factor: float = 4.0
    attn_mean_seq: bool = False
    attn_window: int = 0

    # Output dimensions
    pred_cam_dim: int = 3
    static_conf_dim: int = 6

    # Training
    dropout: float = 0.1

    # Beta aggregation options
    betas_avg: Literal["mean", "bilstm", "rnn_meanpool", "rnn_attn"] = "rnn"
    betas_agg_hidden_dim: int = 64  # Hidden dimension for aggregation RNN models
    betas_agg_num_layers: int = 2  # Number of layers for aggregation RNN models


class MultiGVHMR(nn.Module):
    """MultiGVHMR model following HuggingFace Transformers conventions."""

    def __init__(self, config: Optional[MultiGVHMRConfig] = None, **kwargs):
        super().__init__()

        if not config:
            self.cfg = MultiGVHMRConfig(**kwargs)
        else:
            # Allow kwargs to override config values
            self.cfg = config
            for key, value in kwargs.items():
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)

        # ===== build model ===== #
        # Input (Kp2d)
        # Main token: map d_obs 2 to 32
        self.learned_pos_linear = nn.Linear(2, 32)
        self.learned_pos_params = nn.Parameter(torch.randn(17, 32), requires_grad=True)
        self.embed_noisyobs = Mlp(
            17 * 32,
            hidden_features=self.cfg.latent_dim * 2,
            out_features=self.cfg.latent_dim,
            drop=self.cfg.dropout,
        )

        self._build_condition_embedder()

        # Temporal attention
        if self.cfg.temporal_layers > 0:
            self.temporal_attn = nn.ModuleList(
                [
                    EncoderRoPEBlock(
                        self.cfg.latent_dim,
                        self.cfg.num_heads,
                        mlp_ratio=self.cfg.mlp_ratio,
                        dropout=self.cfg.dropout,
                    )
                    for _ in range(self.cfg.temporal_layers)
                ]
            )

        # Spatial attention
        if self.cfg.spatial_layers > 0:
            self.spatial_attn = nn.ModuleList(
                [
                    SpatialAttention(
                        in_channels=self.cfg.latent_dim,
                        out_channels=self.cfg.latent_dim // self.cfg.num_heads,
                        hidden_dim_factor=self.cfg.spatial_dim_factor,
                        heads=self.cfg.num_heads,
                        dropout=self.cfg.dropout,
                    )
                    for _ in range(self.cfg.spatial_layers)
                ]
            )

        # Output heads
        self.pose_head = Mlp(self.cfg.latent_dim, out_features=self.cfg.pose_dim)

        self.glob_head = Mlp(self.cfg.latent_dim, out_features=self.cfg.glob_dim)

        self.betas_head = Mlp(self.cfg.latent_dim, out_features=self.cfg.betas_dim)

        # Beta aggregation models
        if self.cfg.betas_avg == "bilstm":
            # Bidirectional LSTM aggregation (processes all L*C observations)
            self.betas_agg = BetaAggregationRNN(
                input_dim=self.cfg.betas_dim,
                hidden_dim=self.cfg.betas_agg_hidden_dim,
                num_layers=self.cfg.betas_agg_num_layers,
            )
        elif self.cfg.betas_avg == "rnn_meanpool":
            # Mean pooling + LSTM aggregation (averages over cameras first)
            self.betas_agg = BetaAggregationMeanPooling(
                input_dim=self.cfg.betas_dim,
                hidden_dim=self.cfg.betas_agg_hidden_dim,
                num_layers=self.cfg.betas_agg_num_layers,
            )
        elif self.cfg.betas_avg == "rnn_attn":
            # Attention-based aggregation (learns which frames/views are reliable)
            self.betas_agg = BetaAggregationAttention(
                input_dim=self.cfg.betas_dim,
                hidden_dim=self.cfg.betas_agg_hidden_dim,
                num_layers=self.cfg.betas_agg_num_layers,
            )

        if self.cfg.pred_cam_dim > 0:
            self.pred_cam_head = Mlp(
                self.cfg.latent_dim, out_features=self.cfg.pred_cam_dim
            )
            self.register_buffer(
                "pred_cam_mean", torch.tensor([1.0606, -0.0027, 0.2702]), False
            )
            self.register_buffer(
                "pred_cam_std", torch.tensor([0.1784, 0.0956, 0.0764]), False
            )

        if self.cfg.static_conf_dim > 0:
            self.static_conf_head = Mlp(
                self.cfg.latent_dim, out_features=self.cfg.static_conf_dim
            )

    def _build_condition_embedder(self):
        self.cliffcam_embedder = nn.Sequential(
            nn.Linear(self.cfg.cliffcam_dim, self.cfg.latent_dim),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            zero_module(nn.Linear(self.cfg.latent_dim, self.cfg.latent_dim)),
        )
        if self.cfg.imgseq_dim > 0:
            self.imgseq_embedder = nn.Sequential(
                nn.LayerNorm(self.cfg.imgseq_dim),
                zero_module(nn.Linear(self.cfg.imgseq_dim, self.cfg.latent_dim)),
            )

    def forward(
        self,
        obs=None,
        f_cliffcam=None,
        f_imgseq=None,
        edge_index=None,
    ):
        """
        Args:
            f_imgseq: (P, L, C, 1024)
            f_cliffcam: (P, L, C, 3), CLIFF-Cam parameters (bbx-detection in the full-image)
            f_noisyobs: (P, L, C, 17), noisy pose observation
        """
        P, L, C, J, D = obs.shape
        assert J == 17 and D == 3

        # Main token from observation (2D pose)
        obs = obs.clone()
        visible_mask = obs[..., [2]] > 0.5  # (P, L, J, 1)

        assert visible_mask.shape == (P, L, C, J, 1)

        obs[~visible_mask[..., 0]] = 0  # set low-conf to all zeros
        f_obs = self.learned_pos_linear(obs[..., :2])  # (P, L, C, J, 32)

        f_obs = (
            f_obs * visible_mask
            + self.learned_pos_params.repeat(P, L, C, 1, 1) * ~visible_mask
        )

        x = self.embed_noisyobs(
            f_obs.view(P, L, C, -1)
        )  # (B, L, P, J*32) -> (B, L, P, 512)

        # Condition
        f_to_add = []
        f_to_add.append(self.cliffcam_embedder(f_cliffcam))

        if f_imgseq is not None and hasattr(self, "imgseq_embedder"):
            f_to_add.append(self.imgseq_embedder(f_imgseq))

        for f_delta in f_to_add:
            x = x + f_delta

        pmask = torch.zeros((P, L, C), device=x.device, dtype=torch.bool)
        # pmask = ~length_to_mask(length, L)  # (P, L)
        # pmask = rearrange(~mask, "b l p -> (b p) l")  # (B, L, P) -> (B*P, L)

        if L > self.cfg.max_len:
            attnmask = torch.ones((L, L), device=x.device, dtype=torch.bool)
            for i in range(L):
                min_ind = max(0, i - self.cfg.max_len // 2)
                max_ind = min(L, i + self.cfg.max_len // 2)
                max_ind = max(self.cfg.max_len, max_ind)
                min_ind = min(L - self.cfg.max_len, min_ind)
                attnmask[i, min_ind:max_ind] = False
        else:
            attnmask = None

        if self.cfg.attention_type == "sequential":
            # Temporal attention
            if self.cfg.spatial_layers > 0:
                for temporal_layer in self.temporal_attn:
                    x = temporal_layer(
                        x, attn_mask=attnmask, tgt_key_padding_mask=pmask
                    )

            # Spatial attention
            if self.cfg.spatial_layers > 0:
                spatial_token = rearrange(x.clone(), "p l c d -> (l p c) d")

                for layer in self.spatial_attn:
                    spatial_token = layer(spatial_token, edge_index)

                x = x + rearrange(spatial_token, "(l p c) d -> p l c d", p=P, l=L)

        elif self.cfg.attention_type == "parallel":
            temporal_token, spatial_token = x.clone(), x.clone()

            for temporal_layer in self.temporal_attn:
                temporal_token = temporal_layer(
                    temporal_token, attn_mask=attnmask, tgt_key_padding_mask=pmask
                )

            spatial_token = rearrange(spatial_token, "p l c d -> (l p c) d")
            for layer in self.spatial_attn:
                spatial_token = layer(spatial_token, edge_index)
            spatial_token = rearrange(spatial_token, "(l p c) d -> p l c d", p=P, l=L)

            x = x + temporal_token + spatial_token

        # Output
        pose = self.pose_head(x)
        glob = self.glob_head(x)

        pose = torch.cat([pose, glob], dim=-1)

        betas = self.betas_head(x)
        # Aggregate betas from (P, L, C, betas_dim) to (P, betas_dim)
        if self.cfg.betas_avg == "mean":
            # Simple mean aggregation: apply betas_head then average
            betas = betas.mean((1, 2), keepdim=True).expand(-1, L, C, -1)
        else:
            betas_aggregated = self.betas_agg(betas)
            # Expand back to (P, L, C, betas_dim)
            betas = betas_aggregated.unsqueeze(1).unsqueeze(2).expand(-1, L, C, -1)

        # Output (extra)
        pred_cam = None
        if self.pred_cam_head:
            pred_cam = self.pred_cam_head(x)
            pred_cam = pred_cam * self.pred_cam_std + self.pred_cam_mean
            # min_clamp s to 0.25 (prevent negative prediction)
            torch.clamp_min_(pred_cam[..., 0], 0.25)

        static_conf_logits = None
        if self.static_conf_head:
            static_conf_logits = self.static_conf_head(x)  # (B, L, C')

        output = {
            "pred_pose": pose,
            "pred_betas": betas,
            "pred_cam": pred_cam,
            "static_conf_logits": static_conf_logits,
        }
        return output
