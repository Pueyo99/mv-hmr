"""
RNN-based aggregation models for transforming shape parameters.

These models aggregate shape parameters across temporal (L) and view (C) dimensions
to produce person-specific outputs, encoding the assumption that shape parameters
are invariant to position in sequence and camera viewpoint.
"""

import torch
import torch.nn as nn
from timm.models.vision_transformer import Mlp


class MeanAggregation(nn.Module):
    """
    Projects input to the betas dimension with an MLP, then averages over L and C.

    Args:
        input_dim: Dimension of input features
        output_dim: Dimension of output features

    Input shape: (P, L, C, input_dim)
        P: Number of people
        L: Sequence length (frames)
        C: Number of cameras
        input_dim: Latent dimension of the transformers

    Output shape: (P, output_dim)
    """

    def __init__(
        self, input_dim: int, output_dim: int, mean_dim: tuple, dropout: float = 0.0
    ):
        super().__init__()

        self.fc = Mlp(
            in_features=input_dim,
            out_features=output_dim,
            drop=dropout,
        )

        self.mean_dim = mean_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (P, L, C, D)

        betas = self.fc(x)  # (P, L, C, D)
        betas = betas.mean(self.mean_dim)  # (P, output_dim)

        return betas


class BetasBiLSTMAggregation(nn.Module):
    """
    Bidirectional LSTM-based aggregation.

    Processes all L*C observations per person using a bidirectional LSTM,
    then uses the final hidden states to predict the output.

    Args:
        input_dim: Dimension of input features
        hidden_dim: Hidden dimension of LSTM
        output_dim: Dimension of output features
        num_layers: Number of LSTM layers

    Input shape: (P, L, C, input_dim)
        P: Number of people
        L: Sequence length (frames)
        C: Number of cameras
        input_dim: Latent dimension of the transformers

    Output shape: (P, output_dim)
    """

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2
    ):
        super().__init__()

        # Bidirectional LSTM processes all L*C observations per person
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )

        # Project to final beta parameters
        self.fc = nn.Linear(hidden_dim * 2, output_dim)  # *2 for bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (P, L, C, D)
        P, L, C, D = x.shape

        # Reshape to treat all L*C observations as a sequence per person
        x = x.reshape(P, L * C, D)  # (P, L*C, D)

        # Process with LSTM
        _, (h_n, _) = self.lstm(x)

        # Use final hidden state from both directions
        # h_n shape: (num_layers*2, P, hidden_dim)
        h_forward = h_n[-2, :, :]  # Last layer forward
        h_backward = h_n[-1, :, :]  # Last layer backward
        h_combined = torch.cat([h_forward, h_backward], dim=1)  # (P, hidden_dim*2)

        # Project to output betas
        betas = self.fc(h_combined)  # (P, output_dim)

        return betas


class PoseBiLSTMAggregation(nn.Module):
    """
    Bidirectional LSTM-based aggregation.

    Processes all C observations per person using a bidirectional LSTM,
    then uses the final hidden states to predict the output.

    Args:
        input_dim: Dimension of input features
        hidden_dim: Hidden dimension of LSTM
        output_dim: Dimension of output features
        num_layers: Number of LSTM layers

    Input shape: (P, L, C, input_dim)
        P: Number of people
        L: Sequence length (frames)
        C: Number of cameras
        input_dim: Latent dimension of the transformers

    Output shape: (P, L, output_dim)
    """

    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2
    ):
        super().__init__()

        # Bidirectional LSTM processes all L*C observations per person
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )

        # Project to final beta parameters
        self.fc = nn.Linear(hidden_dim * 2, output_dim)  # *2 for bidirectional

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (P, L, C, D)
        P, L, C, D = x.shape

        # Reshape to treat all C observations as a sequence per person/frame
        x = x.reshape(P * L, C, D)  # (P*L, C, D)

        # Process with LSTM
        _, (h_n, _) = self.lstm(x)

        # Use final hidden state from both directions
        # h_n shape: (num_layers*2, P*L, hidden_dim)
        h_forward = h_n[-2, :, :]  # Last layer forward
        h_backward = h_n[-1, :, :]  # Last layer backward
        h_combined = torch.cat([h_forward, h_backward], dim=1)  # (P*L, hidden_dim*2)

        # Project to output betas
        betas = self.fc(h_combined)  # (P*L, output_dim)

        return betas.reshape(P, L, -1)  # (P, L, output_dim)
