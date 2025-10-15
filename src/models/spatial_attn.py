import math
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.nn.models import MLP
from torch_geometric.typing import (
    OptTensor,
    PairTensor,
)
from torch_geometric.utils import remove_self_loops, softmax


class SpatialAttention(MessagePassing):
    _alpha: OptTensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        hidden_dim_factor: float = 4.0,
        heads: int = 1,
        dropout: float = 0.0,
        seq_len: int = 120,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super().__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout

        self.lin_query = Linear(in_channels, heads * out_channels)
        self.lin_key = Linear(in_channels, heads * out_channels)
        self.lin_value = Linear(in_channels, heads * out_channels)

        self.norm1 = nn.LayerNorm(self.in_channels)

        self.ffn = MLP(
            in_channels=self.in_channels,
            hidden_channels=int(self.in_channels * hidden_dim_factor),
            out_channels=self.in_channels,
            num_layers=3,
            dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(self.in_channels)

        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()

        self.lin_key.reset_parameters()
        self.lin_query.reset_parameters()
        self.lin_value.reset_parameters()
        self.norm1.reset_parameters()
        self.ffn.reset_parameters()
        self.norm2.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
    ) -> Tensor:
        r"""Runs the forward pass of the module.

        Args:
            x (torch.Tensor or (torch.Tensor, torch.Tensor)): The input node
                features.
            edge_index (torch.Tensor or SparseTensor): The edge indices.
        """
        H, C = self.heads, self.out_channels

        x_attn = self.norm1(x)

        query = self.lin_query(x_attn).view(-1, H, C)
        key = self.lin_key(x_attn).view(-1, H, C)
        value = self.lin_value(x_attn).view(-1, H, C)

        attn_scores = self.propagate(
            edge_index, query=query, key=key, value=value, edge_attr=None
        )

        x = x + attn_scores.view(-1, self.heads * self.out_channels)

        x = x + self.ffn(self.norm2(x))
        return x

    def message(
        self, query_i: Tensor, key_j: Tensor, value_j: Tensor, index: Tensor
    ) -> Tensor:
        alpha = (query_i * key_j).sum(dim=-1) / math.sqrt(self.out_channels)
        alpha = softmax(alpha, index)

        self._alpha = alpha
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        out = value_j * alpha.view(-1, self.heads, 1)

        return out


def __repr__(self) -> str:
    return (
        f"{self.__class__.__name__}({self.in_channels}, "
        f"{self.out_channels}, heads={self.heads})"
    )


def fully_connected_indices(
    ptr: torch.Tensor, seq_len: int, self_loops: bool = True
) -> torch.Tensor:
    """
    Create a fully connected edge index for a batch of sequences with variable sizes.

    Args:
        ptr: Pointer tensor indicating the start of each sequence in the batch.
        seq_len: Length of each sequence.

    Returns:
        Edge index tensor of shape [2, num_edges].
    """
    edge_index = []

    start_index = 0
    for i in range(ptr.shape[0] - 1):
        n_people = ptr[i + 1].item() - ptr[i].item()
        n_nodes = n_people * seq_len

        end_index = start_index + n_nodes

        nodes = torch.arange(start_index, end_index + n_nodes, device=ptr.device)

        rows, cols = torch.meshgrid(nodes, nodes, indexing="ij")
        batch_edges = torch.stack([rows.flatten(), cols.flatten()], dim=0)
        edge_index.append(batch_edges)

        start_index = end_index

    edge_index = torch.cat(edge_index, dim=1)
    if not self_loops:
        edge_index = remove_self_loops(edge_index)[0]

    return edge_index


def cross_person_indices(
    ptr: torch.Tensor, seq_len: int, self_loops: bool = True
) -> torch.Tensor:
    """
    Create edges only between the people of the same frame.
    The actual sequence we are creating edges for is a rearranged version of the tensor with shape (P, L, D),
    rearranged as (L*D, D), so it follows the order L0P0, L0P1, ..., L1P0, L1P1, ...
    This is important for the attention mechanism to work correctly.

    Args:
        ptr: Pointer tensor indicating the start of each sequence in the batch.
        seq_len: Length of each sequence.

    Returns:
        Edge index tensor of shape [2, num_edges].
    """
    edge_index = []

    start_index = 0
    for i in range(ptr.shape[0] - 1):
        n_people = ptr[i + 1].item() - ptr[i].item()

        # For each frame, connect all nodes within that frame
        for frame in range(seq_len):
            end_index = start_index + n_people
            nodes = torch.arange(start_index, end_index, device=ptr.device)

            rows, cols = torch.meshgrid(nodes, nodes, indexing="ij")
            frame_edges = torch.stack([rows.flatten(), cols.flatten()], dim=0)

            edge_index.append(frame_edges)

            start_index = end_index

    edge_index = torch.cat(edge_index, dim=1)
    if not self_loops:
        edge_index = remove_self_loops(edge_index)[0]

    return edge_index


def windowed_indices(
    ptr: torch.Tensor, seq_len: int, window: int = 0, self_loops: bool = True
) -> torch.Tensor:
    """
    Create edges only between the people of the same frame + a window around the frame.
    The actual sequence we are creating edges for is a rearranged version of the tensor with shape (P, L, D),
    rearranged as (L*D, D), so it follows the order L0P0, L0P1, ..., L1P0, L1P1, ...
    This is important for the attention mechanism to work correctly.

    Args:
        ptr: Pointer tensor indicating the start of each sequence in the batch.
        seq_len: Length of each sequence.

    Returns:
        Edge index tensor of shape [2, num_edges].
    """
    edge_index = []

    start_index = 0

    total_people = ptr[-1].item()
    total_nodes = total_people * seq_len

    for i in range(ptr.shape[0] - 1):
        n_people = ptr[i + 1].item() - ptr[i].item()

        # For each frame, connect all nodes within that frame
        for frame in range(seq_len):
            end_index = start_index + n_people

            window_start = max(0, start_index - window * n_people)
            window_end = min(end_index + window * n_people, total_nodes)
            nodes = torch.arange(window_start, window_end, device=ptr.device)

            rows, cols = torch.meshgrid(nodes, nodes, indexing="ij")
            frame_edges = torch.stack([rows.flatten(), cols.flatten()], dim=0)

            edge_index.append(frame_edges)

            start_index = end_index

    edge_index = torch.cat(edge_index, dim=1)
    if not self_loops:
        edge_index = remove_self_loops(edge_index)[0]

    return edge_index
