"""SMPL-X head for predicting body model parameters from transformer tokens."""

import torch
import torch.nn as nn


class SMPLXHead(nn.Module):
    """SMPL-X head that predicts body model parameters from cross-attention output tokens.

    Takes output tokens of shape (P, L, C, D) where:
        P = number of people
        L = number of frames
        C = number of camera views
        D = token embedding dimension

    Outputs:
        - betas: (P, 10) - Shape parameters, aggregated across L and C
        - pose: (P, L, 54, 6) - Full body pose (1 global_orient + 53 body joints) in 6D rotation, aggregated across C
        - expression: (P, L, 10) - Facial expression per frame, aggregated across C

    Note: global_orient is the first element (pose[:, :, 0]) of the pose tensor.
    """

    def __init__(
        self,
        token_dim: int = 512,
        betas_dim: int = 10,
        pose_dim: int = 54,  # Total joints including global_orient
        expression_dim: int = 10,
        dropout: float = 0.1,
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
        self.expression_dim = expression_dim

        # Betas head - aggregates across L, C dimensions to get (P, 10)
        self.betas_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, betas_dim),
        )

        # Full pose head (including global_orient) - outputs (P, L, C, 54*6), then aggregates C
        # First joint is global_orient, remaining 53 are body joints
        self.pose_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, self.pose_dim * 6),  # 54 × 6D rotation
        )

        # Expression head - outputs (P, L, C, 10), then aggregates C
        self.expression_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim // 2, expression_dim),
        )

    def forward(self, tokens: torch.Tensor) -> dict:
        """Forward pass of SMPL-X head.

        Args:
            tokens: (P, L, C, D) output tokens from cross-attention decoder

        Returns:
            Dictionary containing:
                - betas: (P, 10)
                - pose: (P, L, 54, 6) - Full pose [global_orient + 53 body joints]
                - global_orient: (P, L, 6) - Convenience reference to pose[:, :, 0]
                - body_pose: (P, L, 53, 6) - Convenience reference to pose[:, :, 1:]
                - expression: (P, L, 10)
        """
        P, L, C, D = tokens.shape

        # Betas: aggregate across L and C dimensions
        betas_feat = tokens.mean(dim=(1, 2))
        betas = self.betas_head(betas_feat)  # (P, 10)

        # Full pose (global_orient + body): aggregate across C
        pose = self.pose_head(tokens)  # (P, L, C, 54*6)
        pose = pose.mean(dim=2)  # (P, L, 54*6)
        pose = pose.reshape(P, L, self.pose_dim, 6)  # (P, L, 54, 6)

        # Expression: aggregate across C
        expression = self.expression_head(tokens)  # (P, L, C, 10)
        expression = expression.mean(dim=2)  # (P, L, 10)

        # Extract global_orient and body_pose for convenience
        global_orient = pose[:, :, 0]  # (P, L, 6)
        body_pose = pose[:, :, 1:]  # (P, L, 53, 6)

        return {
            "betas": betas,
            "pose": pose,  # Full pose including global_orient
            "global_orient": global_orient,  # Convenience reference
            "body_pose": body_pose,  # Convenience reference (53 body joints)
            "expression": expression,
        }
