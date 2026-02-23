from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from pytorch3d.transforms import matrix_to_axis_angle, rotation_6d_to_matrix
from timm.models.vision_transformer import Mlp

from src.models.aggregate import (
    BetasBiLSTMAggregation,
    MeanAggregation,
    PoseBiLSTMAggregation,
)
from src.models.decoder import MVRoPEDecoder
from src.models.heads import CameraHead, SMPLXHead
from src.utils.net import zero_module


@dataclass
class MVHMRConfig:
    """Configuration class for MVHMR (Multi-view Human Mesh Recovery) model.

    This configuration defines the architecture and parameters for a multi-view human mesh
    recovery model that processes multi-view 2D keypoints, camera parameters, and image
    features to predict SMPL-X body parameters.

    Args:
        cliff_dim (int): Dimension of CLIFF camera conditioning features. Default: 3.
        imgfeat_dim (int): Dimension of image sequence features from visual encoder. Default: 1024.
        embedding_dim (int): Hidden dimension for token embeddings and internal representations.
            Default: 512.
        max_len (int): Maximum sequence length for temporal processing. Currently set to a high
            value to avoid length errors. Default: 10000.
        attn_layers (int): Number of cross-attention decoder layers. Default: 2.
        num_heads (int): Number of attention heads in multi-head attention mechanisms. Default: 8.
        mlp_ratio (float): Ratio of MLP hidden dimension to embedding dimension in transformer
            blocks. Default: 4.0.
        dropout (float): Dropout probability applied throughout the network. Default: 0.1.
        decoder_layers (int): Number of MVRoPE decoder layers. Default: 6.
        drop_path_rate (float): Maximum stochastic depth rate for decoder (linearly decayed).
            Default: 0.1.
        pose_dim (int): Dimension of SMPL-X body pose parameters (21 joints × 6D rotation).
            Default: 126.
        orient_dim (int): Dimension of global body orientation (6D rotation). Default: 6.
        betas_dim (int): Dimension of SMPL-X shape parameters (body shape coefficients). Default: 10.
        camera_dim (int): Dimension of camera parameters. Default: 3.
        camera_hidden_dim (int): Hidden dimension for camera head MLP layers. Default: 256.
        camera_prediction_mode (Literal["world_direct", "weak_perspective"]): Camera prediction
            mode. "world_direct" directly predicts world translation, "weak_perspective" predicts
            per-camera weak perspective params (s, tx, ty) and converts to world. Default: "world_direct".
        temporal_consistency (bool): Whether to apply temporal smoothing to camera predictions
            via 1D convolution. Default: False.
        temporal_kernel_size (int): Kernel size for temporal smoothing convolution (if enabled).
            Default: 5.
        betas_agg (Literal["mean", "bilstm"]): Aggregation method for beta parameters across
            views and frames. "mean" applies average pooling, "bilstm" uses bidirectional LSTM.
            Default: "mean".
        pose_agg (Literal["mean", "bilstm"]): Aggregation method for pose parameters across
            views. "mean" applies average pooling, "bilstm" uses bidirectional LSTM.
            Default: "mean".
        agg_hidden_dim (int): Hidden dimension for BiLSTM aggregation modules (when applicable).
            Default: 64.
        agg_num_layers (int): Number of layers for BiLSTM aggregation modules (when applicable).
            Default: 2.
    """

    # Input dimensions
    kps_dim: int = 17 * 2
    cliff_dim: int = 3
    imgfeat_dim: int = 1024
    embedding_dim: int = 512
    # FIXME: error when L > max_len, set to a high value for now
    max_len: int = 10000

    # Decoder Parameters
    decoder_layers: int = 6  # Number of decoder layers
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    drop_path_rate: float = 0.1  # Stochastic depth rate

    # SMPL-X Head Parameters
    pose_dim: int = 55 * 6  # (55J x 6D)
    orient_dim: int = 6  # Global orientation 6D
    betas_dim: int = 10
    expression_dim: int = 10

    # Camera Head Parameters
    camera_dim: int = 3
    camera_hidden_dim: int = 256  # Hidden dimension for camera head MLP
    camera_prediction_mode: Literal["world_direct", "weak_perspective"] = "world_direct"
    temporal_consistency: bool = False  # Whether to apply temporal smoothing
    temporal_kernel_size: int = 5  # Kernel size for temporal convolution


class MVHMR(nn.Module):
    """MVHMR (Multi-view Human Mesh Recovery)."""

    def __init__(self, config: Optional[MVHMRConfig] = None, **kwargs):
        super().__init__()

        if not config:
            self.cfg = MVHMRConfig(**kwargs)
        else:
            # Allow kwargs to override config values
            self.cfg = config
            for key, value in kwargs.items():
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)

        # Input encoders
        self.kps_encoder = Mlp(
            in_features=self.cfg.kps_dim, out_features=self.cfg.embedding_dim
        )
        self.cliffcam_encoder = Mlp(
            in_features=self.cfg.cliff_dim, out_features=self.cfg.embedding_dim
        )

        self.img_encoder = nn.Sequential(
            nn.LayerNorm(self.cfg.imgfeat_dim),
            Mlp(in_features=self.cfg.imgfeat_dim, out_features=self.cfg.embedding_dim),
        )

        # # SMPL-X query token
        # self.smplx_token = nn.Embedding(1, self.cfg.embedding_dim)

        # # Initial decoder tokens
        # self.init_camera = nn.Embedding(1, self.cfg.camera_dim)
        # nn.init.zeros_(self.init_camera.weight)

        # MVRoPE Decoder
        self.decoder = MVRoPEDecoder(
            num_layers=self.cfg.decoder_layers,
            token_dim=self.cfg.embedding_dim,
            context_dim=self.cfg.embedding_dim,
            num_heads=self.cfg.num_heads,
            mlp_ratio=self.cfg.mlp_ratio,
            dropout=self.cfg.dropout,
            drop_path_rate=self.cfg.drop_path_rate,
        )

        # Output heads
        self.smplx_head = SMPLXHead(
            token_dim=self.cfg.embedding_dim,
            betas_dim=self.cfg.betas_dim,
            pose_dim=55,  # 55 total joints (1 global_orient + 54 body)
            expression_dim=self.cfg.expression_dim,
            dropout=self.cfg.dropout,
        )
        self.camera_head = CameraHead(
            token_dim=self.cfg.embedding_dim,
            hidden_dim=self.cfg.camera_hidden_dim,
            dropout=self.cfg.dropout,
            temporal_consistency=self.cfg.temporal_consistency,
            temporal_kernel_size=self.cfg.temporal_kernel_size,
            prediction_mode=self.cfg.camera_prediction_mode,
        )

        # if self.cfg.pred_cam_dim > 0:
        #     self.pred_cam_head = Mlp(
        #         self.cfg.latent_dim, out_features=self.cfg.pred_cam_dim
        #     )
        #     self.register_buffer(
        #         "pred_cam_mean", torch.tensor([1.0606, -0.0027, 0.2702]), False
        #     )
        #     self.register_buffer(
        #         "pred_cam_std", torch.tensor([0.1784, 0.0956, 0.0764]), False
        #     )

    def forward(
        self,
        keypoints: torch.Tensor,
        cliffcam: torch.Tensor,
        imgfeat: torch.Tensor,
        E: torch.Tensor = None,
        K: torch.Tensor = None,
        img_size: torch.Tensor = None,
    ):
        """
        Args:
            keypoints: (P, L, C, 17, 3), 2D keypoints in format (x, y, conf)
            cliffcam: (P, L, C, 3), CLIFF-Cam parameters (cx/f, cy/f, w/f)
            imgfeat: (P, L, C, 1024), image features from visual encoder
        """
        P, L, C, J, D = keypoints.shape
        assert J == 17 and D == 3

        # Main token from observation (2D pose)
        visible_mask = keypoints[..., [2]] > 0.5  # (P, L, C, J, 1)
        assert visible_mask.shape == (P, L, C, J, 1)

        keypoints[~visible_mask[..., 0]] = 0  # Set low-conf to all zeros

        kps_token = self.kps_encoder(
            keypoints[..., :2].reshape(P, L, C, -1)
        )  # (P, L, C, D)
        cliff_token = self.cliffcam_encoder(cliffcam)  # (P, L, C, D)

        img_token = self.img_encoder(imgfeat)  # (P, L, C, D)

        # Create query token
        query_token = kps_token + cliff_token

        # Create context tokens from image features
        context = img_token  # (P, L, C, D)

        # Use MVRoPE decoder: queries attend to context
        out_tokens = self.decoder(
            queries=query_token,
            context=context,
            E=E,
            K=K,
            img_size=img_size,
        )  # (P, L, C, D)

        # Output Heads
        smplx_pred = self.smplx_head(out_tokens)
        camera_pred = self.camera_head(out_tokens)

        output = {
            "smplx": smplx_pred,
            "camera": camera_pred,
        }
        return output
