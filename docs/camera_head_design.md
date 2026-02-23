# Camera Head Design Summary

## Overview

The `CameraHead` module predicts **3D pelvis translation in world coordinates** from multi-view transformer tokens. This design choice aligns with the supervision available in your dataset and provides a clean, multi-view consistent architecture.

## Architecture

### Input

- **Tokens**: `(P, L, C, N, D)`
  - P: Number of people
  - L: Number of frames  
  - C: Number of camera views
  - N: Number of tokens (keypoints + context)
  - D: Token embedding dimension (512)

### Output

- **transl_w**: `(P, L, 3)` - 3D translation in world coordinates (pelvis position)
- **per_view_transl**: `(P, L, C, 3)` - Per-view predictions (for debugging/visualization)

## Key Design Decisions

### 1. **World Coordinate Prediction**

- Directly predicts world-space translation instead of per-camera predictions
- **Rationale**:
  - Loss function expects `transl_w` (world coordinates)
  - Multi-view consistency is naturally enforced
  - Single translation per person per frame (cleaner than C translations)
  - Ground truth available in `smplx_w["transl"]`

### 2. **Multi-View Aggregation Strategy**

The head uses a two-stage aggregation:

**Stage 1: Token Aggregation (within each view)**

- Attention-based pooling over N tokens
- Reduces `(P, L, C, N, D)` → `(P, L, C, D)`
- Learns which tokens are most informative for translation

**Stage 2: View Aggregation (across cameras)**

- Attention-based pooling over C cameras
- Reduces `(P, L, C, D)` → `(P, L, D)`
- Learns to weight views based on reliability/visibility
- More robust than simple averaging

### 3. **Temporal Consistency (Optional)**

When enabled (`temporal_consistency=True`):

- Applies 1D depthwise convolution over temporal dimension
- Kernel size configurable (default: 5)
- Uses residual connection: `output = 0.7 * smoothed + 0.3 * original`
- Helps reduce jitter in predictions
- Can be disabled for frame-independent predictions

### 4. **Pelvis as Root Joint**

- Translation represents the SMPL-X pelvis (root joint) position
- Standard choice for SMPL-X models
- Compatible with existing ground truth

## Configuration Parameters

```python
# In MVHMRConfig:
camera_dim: int = 3                      # Output dimension (x, y, z)
camera_hidden_dim: int = 256             # MLP hidden dimension
temporal_consistency: bool = False       # Enable temporal smoothing
temporal_kernel_size: int = 5           # Smoothing kernel size
```

## Usage Example

```python
# Initialize
camera_head = CameraHead(
    token_dim=512,
    hidden_dim=256,
    dropout=0.1,
    temporal_consistency=True,  # Enable smoothing
    temporal_kernel_size=5
)

# Forward pass
tokens = ...  # (P, L, C, N, D) from cross-attention decoder
output = camera_head(tokens)

transl_w = output["transl_w"]              # (P, L, 3) - world translation
per_view_transl = output["per_view_transl"]  # (P, L, C, 3) - per-view preds
```

## Integration with Loss Function

The output `transl_w` directly feeds into your existing `TranslationLoss`:

```python
# In training loop
preds = model(keypoints, cliffcam, imgfeat, E, K, img_size)
camera_output = preds["camera"]  # From camera head

loss, loss_dict = criterion(
    preds={
        "transl": camera_output["transl_w"],  # World translation
        "global_orient": smplx_output["global_orient"],
        "betas": smplx_output["betas"],
        "body_pose": smplx_output["pose"],
        # ...
    },
    targets={
        "transl": targets["smpl_params_w"]["transl"],  # Ground truth
        # ...
    },
    Rt=extrinsics,
    K=intrinsics,
    ptr=ptr
)
```

## Benefits of This Design

1. ✅ **Supervision Compatible**: Matches `TranslationLoss` expectations
2. ✅ **Multi-View Consistent**: Single world-space prediction per frame
3. ✅ **Flexible Aggregation**: Learned attention weights for views
4. ✅ **Optional Smoothing**: Temporal consistency when needed
5. ✅ **Interpretable**: Per-view predictions available for analysis
6. ✅ **Coordinate System Agnostic**: No assumptions about world frame

## Alternatives Considered

### Alt 1: Per-Camera Prediction + Conversion

- Predict `(P, L, C, 3)` in camera coords
- Convert to world using extrinsics
- Average across views
- **Rejected**: More complex, redundant predictions

### Alt 2: Weak Perspective Camera

- Predict scale, translation in image space
- Convert using bounding boxes and intrinsics
- **Rejected**: Less direct, requires additional conversions

### Alt 3: Simple Mean Aggregation

- Average view features without attention
- **Rejected**: Less robust to occlusions/poor views

## Future Enhancements

- **Uncertainty Estimation**: Predict confidence per view
- **View Selection**: Dynamically weight/select best views
- **Velocity Prediction**: Predict local velocities instead of absolute positions
- **Multi-Scale Features**: Incorporate features at different temporal scales
