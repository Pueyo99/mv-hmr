from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp

from src.models.decoders.mvrope import MVRoPEDecoder
from src.models.heads import CameraHead, SMPLXHead


@dataclass
class MVHMRConfig:
    """Configuration class for MVHMR (Multi-view Human Mesh Recovery) model.

    This configuration defines the architecture and parameters for a multi-view human mesh
    recovery model that processes multi-view 2D keypoints, camera parameters, and image
    features to predict SMPL-X body parameters.
    """

    # Input dimensions
    kps_dim: int = 17 * 3
    conf_dim: int = 17
    cliff_dim: int = 3
    imgfeat_dim: int = 1024
    embedding_dim: int = 512
    max_len: int = 10000

    # Decoder Parameters
    decoder_layers: int = 6
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    drop_path_rate: float = 0.1

    # Decoder type selection
    decoder_type: Literal["transformer", "mvv_scan", "mvmp_mvv_scan"] = "mvv_scan"

    # SSM parameters (used by mvv_scan)
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    ssm_ratio: float = 2.0

    # MVMP parameters (used by mvmp_mvv_scan)
    mvmp_layers: int = 1

    # SMPL-X Head Parameters
    pose_dim: int = 55 * 6
    orient_dim: int = 6
    betas_dim: int = 10
    expression_dim: int = 10
    multi_person: bool = False  # attend over P'*C tokens per sample (requires ptr at runtime)

    # Camera Head Parameters
    camera_hidden_dim: int = 256
    camera_head_scale_factor: float = 1.0  # CLIFF scale factor for weak-perspective depth


class Encoder(nn.Module):
    def __init__(self, config: MVHMRConfig):
        super().__init__()
        self.cfg = config
        self.kps_encoder = Mlp(
            in_features=self.cfg.kps_dim, out_features=self.cfg.embedding_dim
        )
        # self.conf_encoder = Mlp(
        #     in_features=self.cfg.conf_dim, out_features=self.cfg.embedding_dim
        # )

        self.cliffcam_encoder = Mlp(
            in_features=self.cfg.cliff_dim, out_features=self.cfg.embedding_dim
        )
        self.img_encoder = nn.Sequential(
            nn.LayerNorm(self.cfg.imgfeat_dim),
            Mlp(in_features=self.cfg.imgfeat_dim, out_features=self.cfg.embedding_dim),
        )

    def forward(
        self, keypoints: torch.Tensor, cliffcam: torch.Tensor, imgfeat: torch.Tensor
    ):
        P, L, C, J, D = keypoints.shape
        assert J == 17 and D == 3
        visible_mask = keypoints[..., [2]] > 0.5
        keypoints[~visible_mask[..., 0]] = 0

        kps_token = self.kps_encoder(keypoints[..., :3].reshape(P, L, C, -1))
        cliff_token = self.cliffcam_encoder(cliffcam)
        img_token = self.img_encoder(imgfeat)

        # Per-(frame, camera) mean confidence: (P, L, C)
        conf_score = keypoints[..., 2].mean(dim=-1)

        query_token = kps_token + cliff_token
        context = img_token
        return query_token, context, conf_score


class MainDecoder(nn.Module):
    def __init__(self, config: MVHMRConfig):
        super().__init__()
        self.cfg = config

        # Common kwargs shared by all decoders
        _base_kwargs = dict(
            num_layers=self.cfg.decoder_layers,
            token_dim=self.cfg.embedding_dim,
            context_dim=self.cfg.embedding_dim,
            num_heads=self.cfg.num_heads,
            mlp_ratio=self.cfg.mlp_ratio,
            dropout=self.cfg.dropout,
            drop_path_rate=self.cfg.drop_path_rate,
        )

        if self.cfg.decoder_type == "mvv_scan":
            from src.models.decoders.mvv import MVVScanDecoder

            self.decoder = MVVScanDecoder(
                **_base_kwargs,
                d_state=self.cfg.mamba_d_state,
                ssm_ratio=self.cfg.ssm_ratio,
                d_conv=self.cfg.mamba_d_conv,
            )
        elif self.cfg.decoder_type == "mvmp_mvv_scan":
            from src.models.decoders.mvmp import MVMPDecoder
            from src.models.decoders.mvv import MVVScanDecoder

            self.mvmp = MVMPDecoder(
                num_layers=self.cfg.mvmp_layers,
                token_dim=self.cfg.embedding_dim,
                num_heads=self.cfg.num_heads,
                mlp_ratio=self.cfg.mlp_ratio,
                dropout=self.cfg.dropout,
                drop_path_rate=self.cfg.drop_path_rate,
            )
            self.decoder = MVVScanDecoder(
                **_base_kwargs,
                d_state=self.cfg.mamba_d_state,
                ssm_ratio=self.cfg.ssm_ratio,
                d_conv=self.cfg.mamba_d_conv,
            )
        else:
            self.decoder = MVRoPEDecoder(
                **_base_kwargs,
            )

    def forward(self, queries, context, E, K, img_size, conf_score=None):
        if self.cfg.decoder_type == "mvmp_mvv_scan":
            # Fuse queries + context, then run MVMP (multi-person attention)
            x = queries + context
            x = self.mvmp(x, E, K, img_size)
            # MVV internally does queries + context, so pass x and zeros
            # to avoid doubling the signal
            return self.decoder(
                queries=x, context=torch.zeros_like(x), E=E, K=K, img_size=img_size,
                conf_score=conf_score,
            )
        return self.decoder(
            queries=queries, context=context, E=E, K=K, img_size=img_size,
            conf_score=conf_score,
        )


class PredictionHeads(nn.Module):
    def __init__(self, config: MVHMRConfig):
        super().__init__()
        self.cfg = config
        self.smplx_head = SMPLXHead(
            token_dim=self.cfg.embedding_dim,
            betas_dim=self.cfg.betas_dim,
            pose_dim=55,
            expression_dim=self.cfg.expression_dim,
            dropout=self.cfg.dropout,
            num_heads=self.cfg.num_heads,
            multi_person=self.cfg.multi_person,
        )
        self.camera_head = CameraHead(
            token_dim=self.cfg.embedding_dim,
            hidden_dim=self.cfg.camera_hidden_dim,
            dropout=self.cfg.dropout,
            default_scale_factor=self.cfg.camera_head_scale_factor,
        )

    def forward(
        self,
        out_tokens: torch.Tensor,
        bbx_xys: Optional[torch.Tensor] = None,
        K: Optional[torch.Tensor] = None,
        extrinsics: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        ptr: Optional[torch.Tensor] = None,
    ):
        smplx_pred = self.smplx_head(out_tokens, extrinsics=extrinsics, mask=mask, ptr=ptr)
        camera_pred = self.camera_head(
            out_tokens,
            bbx_xys=bbx_xys,
            K=K,
            extrinsics=extrinsics,
            mask=mask,
        )
        return {"smplx": smplx_pred, "camera": camera_pred}


class MVHMR(nn.Module):
    """MVHMR (Multi-view Human Mesh Recovery)."""

    def __init__(self, config: Optional[MVHMRConfig] = None, **kwargs):
        super().__init__()
        if not config:
            self.cfg = MVHMRConfig(**kwargs)
        else:
            self.cfg = config
            for key, value in kwargs.items():
                if hasattr(self.cfg, key):
                    setattr(self.cfg, key, value)

        self.encoder = Encoder(self.cfg)
        self.decoder = MainDecoder(self.cfg)
        self.prediction_heads = PredictionHeads(self.cfg)

    def forward(
        self,
        keypoints: torch.Tensor,
        cliffcam: torch.Tensor,
        imgfeat: torch.Tensor,
        E: torch.Tensor = None,
        K: torch.Tensor = None,
        img_size: torch.Tensor = None,
        bbx_xys: torch.Tensor = None,
        mask: Optional[torch.Tensor] = None,
        ptr: Optional[torch.Tensor] = None,
    ):
        query_token, context, conf_score = self.encoder(keypoints, cliffcam, imgfeat)
        out_tokens = self.decoder(query_token, context, E, K, img_size, conf_score=conf_score)
        output = self.prediction_heads(
            out_tokens,
            bbx_xys=bbx_xys,
            K=K,
            extrinsics=E,
            mask=mask,
            ptr=ptr,
        )
        return output
