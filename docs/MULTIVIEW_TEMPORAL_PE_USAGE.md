# Multi-View Temporal Positional Encoding (PRoPE + RoPE)

This document describes the usage of the `MultiViewTemporalPE` module, which combines:
- **PRoPE** (Projection-based Rotary Position Embedding) for camera geometry encoding
- **RoPE** (Rotary Position Embedding) for temporal position encoding

## Overview

The module is designed for multi-camera, multi-frame scenarios where you want to encode:
1. **Geometric relationships** between different camera views (using camera projection matrices)
2. **Temporal relationships** between frames in a sequence (using standard RoPE)

### Input Shape: `(P, L, C, D)`
- `P`: Number of people / batch size
- `L`: Number of frames / sequence length
- `C`: Number of cameras / views
- `D`: Latent dimension (must be divisible by 4)

### How It Works

The module splits the feature dimension into two equal halves:
- **First half (D/2)**: Encodes camera geometry using PRoPE with projection matrices
- **Second half (D/2)**: Encodes temporal positions using standard RoPE

```
[-------- D dimensions --------]
[--- PRoPE ---][--- RoPE ---]
  (camera)      (temporal)
     D/2           D/2
```

## Installation

The module is located at `src/models/multiview_temporal_pe.py`:

```python
from src.models.multiview_temporal_pe import MultiViewTemporalPE
```

## Basic Usage

### 1. Simple Forward Pass

The easiest way to use the module:

```python
import torch
from src.models.multiview_temporal_pe import MultiViewTemporalPE

# Create module
pe = MultiViewTemporalPE(
    latent_dim=128,        # Feature dimension (must be divisible by 4)
    max_seq_len=120,       # Maximum temporal sequence length
    num_cameras=4,         # Number of cameras (optional, can be dynamic)
    image_width=224,       # Image width for normalizing intrinsics
    image_height=224,      # Image height for normalizing intrinsics
    use_camera_proj=True,  # Use full projection (intrinsics + extrinsics)
)

# Prepare inputs
batch_size = 2
seq_len = 16
num_cameras = 4
latent_dim = 128

q = torch.randn(batch_size, seq_len, num_cameras, latent_dim)
k = torch.randn(batch_size, seq_len, num_cameras, latent_dim)
v = torch.randn(batch_size, seq_len, num_cameras, latent_dim)

# Camera parameters
viewmats = torch.randn(batch_size, num_cameras, 4, 4)  # Extrinsics
Ks = torch.randn(batch_size, num_cameras, 3, 3)        # Intrinsics (optional)

# Apply encoding and compute attention
output = pe(q, k, v, viewmats, Ks)
# Output shape: (batch_size, seq_len, num_cameras, latent_dim)
```

### 2. Efficient Usage with Caching

For better performance when applying to multiple batches with the same cameras:

```python
# Precompute and cache transformations
pe.precompute_and_cache(viewmats, Ks)

# Now apply to Q, K, V separately
q_encoded = pe.apply_to_q(q)
k_encoded = pe.apply_to_kv(k)
v_encoded = pe.apply_to_kv(v)

# Reshape for attention: (P, L, C, D) -> (P*C, L, D)
# This treats each camera independently for temporal attention
P, L, C, D = q_encoded.shape
q_flat = q_encoded.reshape(P * C, L, D)
k_flat = k_encoded.reshape(P * C, L, D)
v_flat = v_encoded.reshape(P * C, L, D)

# Compute attention
import torch.nn.functional as F
out_flat = F.scaled_dot_product_attention(q_flat, k_flat, v_flat)

# Reshape back and apply inverse encoding
out = out_flat.reshape(P, L, C, D)
output = pe.apply_to_o(out)
```

## Integration with Transformer Attention

### Example: Custom Attention Layer

```python
import math
import torch
import torch.nn as nn
from einops import einsum
from src.models.multiview_temporal_pe import MultiViewTemporalPE


class MultiViewTemporalAttention(nn.Module):
    """Multi-head attention with multi-view temporal positional encoding."""

    def __init__(self, embed_dim, num_heads, max_seq_len=120, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Multi-view temporal positional encoding
        self.pe = MultiViewTemporalPE(
            latent_dim=self.head_dim,
            max_seq_len=max_seq_len,
        )

        # Linear projections
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, viewmats, Ks=None, attn_mask=None):
        """
        Args:
            x: Input of shape (P, L, C, embed_dim)
            viewmats: Camera extrinsics of shape (P, C, 4, 4)
            Ks: Camera intrinsics of shape (P, C, 3, 3)
            attn_mask: Optional attention mask

        Returns:
            Output of shape (P, L, C, embed_dim)
        """
        P, L, C, _ = x.shape

        # Linear projections
        xq = self.query(x)  # (P, L, C, embed_dim)
        xk = self.key(x)
        xv = self.value(x)

        # Reshape for multi-head: (P, L, C, num_heads, head_dim)
        xq = xq.view(P, L, C, self.num_heads, self.head_dim)
        xk = xk.view(P, L, C, self.num_heads, self.head_dim)
        xv = xv.view(P, L, C, self.num_heads, self.head_dim)

        # Transpose to (P, num_heads, L, C, head_dim)
        xq = xq.permute(0, 3, 1, 2, 4)
        xk = xk.permute(0, 3, 1, 2, 4)
        xv = xv.permute(0, 3, 1, 2, 4)

        # Apply positional encoding per head
        outputs = []
        for h in range(self.num_heads):
            q_h = xq[:, h]  # (P, L, C, head_dim)
            k_h = xk[:, h]
            v_h = xv[:, h]

            # Apply multi-view temporal PE
            # Cache camera transformations (same for all heads)
            if h == 0:
                self.pe.precompute_and_cache(viewmats, Ks)

            q_enc = self.pe.apply_to_q(q_h)
            k_enc = self.pe.apply_to_kv(k_h)
            v_enc = self.pe.apply_to_kv(v_h)

            # Flatten for attention: (P*C, L, head_dim)
            q_flat = q_enc.reshape(P * C, L, self.head_dim)
            k_flat = k_enc.reshape(P * C, L, self.head_dim)
            v_flat = v_enc.reshape(P * C, L, self.head_dim)

            # Compute attention scores
            attn_score = torch.bmm(q_flat, k_flat.transpose(-2, -1)) / math.sqrt(self.head_dim)

            if attn_mask is not None:
                attn_score = attn_score.masked_fill(attn_mask, float('-inf'))

            attn_score = torch.softmax(attn_score, dim=-1)
            attn_score = self.dropout(attn_score)

            # Apply attention
            out_flat = torch.bmm(attn_score, v_flat)  # (P*C, L, head_dim)
            out_h = out_flat.reshape(P, L, C, self.head_dim)

            # Apply inverse encoding
            out_h = self.pe.apply_to_o(out_h)

            outputs.append(out_h)

        # Concatenate heads: (P, L, C, num_heads, head_dim)
        output = torch.stack(outputs, dim=3)

        # Reshape to (P, L, C, embed_dim)
        output = output.reshape(P, L, C, self.embed_dim)

        # Final projection
        output = self.proj(output)

        return output
```

### Example: Transformer Block

```python
from timm.models.vision_transformer import Mlp


class MultiViewTemporalBlock(nn.Module):
    """Transformer block with multi-view temporal attention."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = MultiViewTemporalAttention(hidden_size, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=lambda: nn.GELU(approximate="tanh"),
            drop=dropout,
        )

    def forward(self, x, viewmats, Ks=None, attn_mask=None):
        """
        Args:
            x: Input of shape (P, L, C, hidden_size)
            viewmats: Camera extrinsics
            Ks: Camera intrinsics
            attn_mask: Attention mask
        """
        # Self-attention with residual
        x = x + self.attn(self.norm1(x), viewmats, Ks, attn_mask)

        # MLP with residual
        x = x + self.mlp(self.norm2(x))

        return x
```

## Configuration Options

### Constructor Parameters

```python
MultiViewTemporalPE(
    latent_dim: int,              # Feature dimension (must be divisible by 4)
    max_seq_len: int = 120,       # Maximum temporal sequence length
    num_cameras: Optional[int] = None,  # Number of cameras (can be dynamic)
    image_width: int = 224,       # Image width for normalizing intrinsics
    image_height: int = 224,      # Image height for normalizing intrinsics
    use_camera_proj: bool = True, # Use full projection (K + extrinsics)
    prope_freq_base: float = 100.0,   # Base frequency for PRoPE
    prope_freq_scale: float = 1.0,    # Frequency scale for PRoPE
)
```

### Camera Parameters

**viewmats** (Required): Camera extrinsics
- Shape: `(P, C, 4, 4)`
- Format: SE(3) transformation matrices (camera ← world)
- Must be valid 4x4 homogeneous transformation matrices

**Ks** (Optional): Camera intrinsics
- Shape: `(P, C, 3, 3)`
- Format: Standard camera intrinsic matrices
- If provided: P = lift(K) @ viewmats (image ← world projection)
- If None: P = viewmats (GTA formula, camera ← world)

Example camera parameters:
```python
# Extrinsics: camera pose in world coordinates
viewmats = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(P, C, 4, 4).clone()
viewmats[:, :, :3, 3] = torch.randn(P, C, 3)  # Random translations

# Intrinsics: focal length and principal point
Ks = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(P, C, 3, 3).clone()
Ks[:, :, 0, 0] = 500.0  # fx
Ks[:, :, 1, 1] = 500.0  # fy
Ks[:, :, 0, 2] = 112.0  # cx
Ks[:, :, 1, 2] = 112.0  # cy
```

## Advanced Usage

### Using Only Extrinsics (No Intrinsics)

If camera intrinsics are not available or not needed:

```python
pe = MultiViewTemporalPE(
    latent_dim=128,
    use_camera_proj=False,  # Use GTA formula (extrinsics only)
)

# Pass only extrinsics
output = pe(q, k, v, viewmats, Ks=None)
```

### Dynamic Number of Cameras

The module can handle varying numbers of cameras:

```python
pe = MultiViewTemporalPE(latent_dim=128, num_cameras=None)

# First batch: 4 cameras
q1 = torch.randn(2, 16, 4, 128)
viewmats1 = torch.randn(2, 4, 4, 4)
out1 = pe(q1, k1, v1, viewmats1)

# Second batch: 6 cameras (automatically adapts)
q2 = torch.randn(2, 16, 6, 128)
viewmats2 = torch.randn(2, 6, 4, 4)
out2 = pe(q2, k2, v2, viewmats2)
```

### Tuning PRoPE Frequencies

Adjust the frequency parameters for different scales:

```python
pe = MultiViewTemporalPE(
    latent_dim=128,
    prope_freq_base=100.0,   # Higher = slower variation across cameras
    prope_freq_scale=1.0,    # Scaling factor
)
```

## Implementation Details

### Dimension Split

For `latent_dim = 128`:
- **PRoPE dimensions**: `[0:64]` - First 64 dimensions encode camera geometry
- **RoPE dimensions**: `[64:128]` - Last 64 dimensions encode temporal positions

### Transformation Pipeline

**For Queries (Q):**
1. Apply `P^T` (projection matrix transpose) to first half
2. Apply temporal RoPE to second half

**For Keys/Values (K/V):**
1. Apply `P^-1` (inverse projection) to first half
2. Apply temporal RoPE to second half

**For Output (O):**
1. Apply inverse temporal RoPE to second half
2. Apply `P` (forward projection) to first half

### Attention Computation

The module flattens `(P, L, C, D)` to `(P*C, L, D)` for attention, which:
- Treats each camera independently
- Allows temporal attention within each camera view
- PRoPE encoding captures cross-camera geometric relationships in the feature space

## Performance Tips

1. **Use caching** when applying to multiple Q/K/V with same cameras:
   ```python
   pe.precompute_and_cache(viewmats, Ks)
   # Then use apply_to_q(), apply_to_kv(), apply_to_o()
   ```

2. **Batch camera parameters** to minimize overhead

3. **Choose appropriate `max_seq_len`** to avoid unnecessary computation:
   ```python
   pe = MultiViewTemporalPE(latent_dim=128, max_seq_len=120)  # Match your data
   ```

## Comparison with Standard Approaches

| Approach | Camera Encoding | Temporal Encoding | Multi-View Aware |
|----------|----------------|-------------------|------------------|
| Standard RoPE | ✗ None | ✓ RoPE | ✗ No |
| Learned PE | ✗ Learned | ✗ Learned | ✗ No |
| PRoPE Only | ✓ Projection | ✗ None | ✓ Yes |
| **MultiViewTemporalPE** | ✓ **PRoPE** | ✓ **RoPE** | ✓ **Yes** |

## References

- **RoPE**: Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021)
- **PRoPE**: "Cameras as Relative Positional Encoding" (2024) - https://arxiv.org/pdf/2507.10496

## Troubleshooting

### Error: "latent_dim must be divisible by 4"
Ensure your feature dimension is divisible by 4:
```python
# Good: 64, 128, 256, 512
pe = MultiViewTemporalPE(latent_dim=128)

# Bad: 100, 150
# Will raise AssertionError
```

### Error: "Must call precompute_and_cache() first"
When using `apply_to_*` methods, call `precompute_and_cache()` first:
```python
pe.precompute_and_cache(viewmats, Ks)
q_enc = pe.apply_to_q(q)  # Now works
```

### Shape Mismatch
Ensure input shapes match `(P, L, C, D)`:
```python
# Correct
q = torch.randn(2, 16, 4, 128)  # (P=2, L=16, C=4, D=128)

# Incorrect
q = torch.randn(2, 4, 16, 128)  # Wrong order: (P, C, L, D)
```

## License

This implementation is based on the PRoPE paper (MIT License) and follows PyTorch best practices.
