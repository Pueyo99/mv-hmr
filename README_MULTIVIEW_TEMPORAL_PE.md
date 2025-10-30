# Multi-View Temporal Positional Encoding

A PyTorch module combining **PRoPE** (Projection-based Rotary Position Embedding) for camera geometry and **RoPE** (Rotary Position Embedding) for temporal sequences.

## Quick Start

```python
from src.models.multiview_temporal_pe import MultiViewTemporalPE

# Create module
pe = MultiViewTemporalPE(latent_dim=128, max_seq_len=120)

# Prepare inputs (P, L, C, D) - People, Length, Cameras, Dimensions
q = torch.randn(2, 16, 4, 128)  # Queries
k = torch.randn(2, 16, 4, 128)  # Keys
v = torch.randn(2, 16, 4, 128)  # Values

# Camera parameters
viewmats = torch.randn(2, 4, 4, 4)  # Extrinsics (P, C, 4, 4)
Ks = torch.randn(2, 4, 3, 3)        # Intrinsics (P, C, 3, 3) - optional

# Apply encoding and compute attention
output = pe(q, k, v, viewmats, Ks)
```

## Features

✓ **Dual encoding**: Camera geometry (PRoPE) + Temporal positions (RoPE)
✓ **Efficient caching**: Precompute transformations for repeated use
✓ **Dynamic cameras**: Handles varying number of cameras
✓ **Flexible**: Works with or without camera intrinsics
✓ **Drop-in replacement**: Compatible with standard attention mechanisms

## Architecture

```
Input: (P, L, C, D)
       │
       ├─ First D/2 dims  → PRoPE (camera projection matrices)
       └─ Last D/2 dims   → RoPE (temporal positions)
       │
       ↓
Output: (P, L, C, D)
```

## Files

- **Module**: [src/models/multiview_temporal_pe.py](src/models/multiview_temporal_pe.py)
- **Documentation**: [docs/MULTIVIEW_TEMPORAL_PE_USAGE.md](docs/MULTIVIEW_TEMPORAL_PE_USAGE.md)
- **Examples**: [examples/multiview_temporal_pe_example.py](examples/multiview_temporal_pe_example.py)

## Key Methods

```python
# Method 1: Direct forward (easiest)
output = pe(q, k, v, viewmats, Ks)

# Method 2: Cached transforms (most efficient)
pe.precompute_and_cache(viewmats, Ks)
q_enc = pe.apply_to_q(q)
k_enc = pe.apply_to_kv(k)
v_enc = pe.apply_to_kv(v)
# ... compute attention ...
output = pe.apply_to_o(attention_output)
```

## Requirements

- `latent_dim` must be divisible by 4
- Input shape: `(P, L, C, D)` where D = latent_dim
- Camera extrinsics: `(P, C, 4, 4)` - SE(3) matrices
- Camera intrinsics (optional): `(P, C, 3, 3)`

## Running Examples

```bash
# Run all examples
PYTHONPATH=. python examples/multiview_temporal_pe_example.py

# Run tests
python src/models/multiview_temporal_pe.py
```

## Integration Example

```python
import torch.nn as nn
from src.models.multiview_temporal_pe import MultiViewTemporalPE

class MyAttentionLayer(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.pe = MultiViewTemporalPE(latent_dim=embed_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, viewmats, Ks):
        # x: (P, L, C, embed_dim)
        qkv = self.qkv(x).chunk(3, dim=-1)
        q, k, v = qkv

        # Apply multi-view temporal positional encoding
        out = self.pe(q, k, v, viewmats, Ks)

        return self.proj(out)
```

## References

- **RoPE**: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
- **PRoPE**: "Cameras as Relative Positional Encoding" (2024) - [arXiv:2507.10496](https://arxiv.org/pdf/2507.10496)

## License

MIT License (based on PRoPE implementation)
