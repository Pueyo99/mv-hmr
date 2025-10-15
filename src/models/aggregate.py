"""
RNN-based aggregation models for transforming shape parameters.

These models aggregate shape parameters across temporal (L) and view (C) dimensions
to produce person-specific outputs, encoding the assumption that shape parameters
are invariant to position in sequence and camera viewpoint.
"""

import torch
import torch.nn as nn


class BetaAggregationRNN(nn.Module):
    """
    Bidirectional LSTM-based aggregation.

    Processes all L*C observations per person using a bidirectional LSTM,
    then uses the final hidden states to predict person-specific betas.

    Args:
        input_dim: Dimension of input features (default: 10 for SMPL betas)
        hidden_dim: Hidden dimension of LSTM (default: 64)
        num_layers: Number of LSTM layers (default: 2)

    Input shape: (P, L, C, input_dim)
        P: Number of people
        L: Sequence length (frames)
        C: Number of cameras
        input_dim: Feature dimension

    Output shape: (P, input_dim)
    """

    def __init__(self, input_dim=10, hidden_dim=64, num_layers=2):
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
        self.fc = nn.Linear(hidden_dim * 2, input_dim)  # *2 for bidirectional

    def forward(self, x):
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
        betas = self.fc(h_combined)  # (P, D)

        return betas


class BetaAggregationMeanPooling(nn.Module):
    """
    Mean pooling + LSTM aggregation.

    First averages over cameras (encoding view invariance), then processes
    the temporal sequence with an LSTM.

    Args:
        input_dim: Dimension of input features (default: 10 for SMPL betas)
        hidden_dim: Hidden dimension of LSTM (default: 64)
        num_layers: Number of LSTM layers (default: 2)

    Input shape: (P, L, C, input_dim)
    Output shape: (P, input_dim)
    """

    def __init__(self, input_dim=10, hidden_dim=64, num_layers=2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        # x shape: (P, L, C, D)
        # First average over cameras (since views should give same shape)
        x = x.mean(dim=2)  # (P, L, D)

        # Process temporal sequence with LSTM
        _, (h_n, _) = self.lstm(x)

        # Use final hidden state
        h_final = h_n[-1, :, :]  # (P, hidden_dim)

        # Project to output betas
        betas = self.fc(h_final)  # (P, D)

        return betas


class BetaAggregationAttention(nn.Module):
    """
    Attention-based aggregation.

    Uses bidirectional LSTM to encode all observations, then applies attention
    mechanism to learn which frames/views are most reliable for determining shape.

    Args:
        input_dim: Dimension of input features (default: 10 for SMPL betas)
        hidden_dim: Hidden dimension of LSTM (default: 64)
        num_layers: Number of LSTM layers (default: 1)

    Input shape: (P, L, C, input_dim)
    Output shape: (P, input_dim)
    """

    def __init__(self, input_dim=10, hidden_dim=64, num_layers=1):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
        )

        # Attention mechanism
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, input_dim)

    def forward(self, x):
        # x shape: (P, L, C, D)
        P, L, C, D = x.shape

        # Reshape to sequence
        x = x.reshape(P, L * C, D)  # (P, L*C, D)

        # Process with LSTM
        lstm_out, _ = self.lstm(x)  # (P, L*C, hidden_dim*2)

        # Compute attention weights
        attention_scores = self.attention(lstm_out)  # (P, L*C, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)  # (P, L*C, 1)

        # Weighted sum of LSTM outputs
        context = (lstm_out * attention_weights).sum(dim=1)  # (P, hidden_dim*2)

        # Project to output betas
        betas = self.fc(context)  # (P, D)

        return betas
