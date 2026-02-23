# Camera Head: Prediction Mode Comparison

## Overview

The `CameraHead` module now supports **two prediction modes** for estimating 3D pelvis translation in world coordinates:

1. **`world_direct`** - Direct world-space prediction (default)
2. **`weak_perspective`** - Weak perspective camera parameters → camera coords → world coords

Both modes produce the same output format: `transl_w (P, L, 3)`, but use different intermediate representations and supervision strategies.

---

## Mode 1: World Direct

### Architecture

```
Tokens (P,L,C,N,D) 
  → Token Pooling → (P,L,C,D)
  → View Aggregation → (P,L,D)
  → MLP → transl_w (P,L,3)
```

### Key Characteristics

- ✅ **Simplest approach**: Direct prediction of world coordinates
- ✅ **Multi-view fusion**: Aggregates view information before prediction
- ✅ **Coordinate agnostic**: No assumptions about camera calibration quality
- ⚠️ **Less interpretable**: No per-camera intermediate predictions

### When to Use

- When you trust multi-view aggregation
- When camera calibration might be noisy
- For simpler, more direct supervision

### Configuration

```python
config = MVHMRConfig(
    camera_prediction_mode="world_direct",
    # ... other params
)
```

---

## Mode 2: Weak Perspective

### Architecture

```
Tokens (P,L,C,N,D)
  → Token Pooling → (P,L,C,D)
  → MLP → weak_cam (P,L,C,3)  # (s, tx, ty) per camera
  → weak_cam_to_camera_translation() → transl_c (P,L,C,3)
  → camera_to_world_translation() → transl_w_per_cam (P,L,C,3)
  → Mean Aggregation → transl_w (P,L,3)
```

### Conversion Steps

#### Step 1: Weak Perspective → Camera Translation

Uses the standard weak perspective camera model:

```python
s, tx, ty = weak_cam[..., 0], weak_cam[..., 1], weak_cam[..., 2]
focal_length = K[..., 0, 0]
sb = s * bbx_size
tz = 2 * focal_length / sb
cx = 2 * (bbx_center_x - principal_x) / sb  
cy = 2 * (bbx_center_y - principal_y) / sb
transl_c = [tx + cx, ty + cy, tz]
```

#### Step 2: Camera → World Transformation

```python
R_inv = extrinsics[..., :3, :3].transpose(-1, -2)
t = extrinsics[..., :3, 3]
transl_w = R_inv @ (transl_c - t)
```

### Key Characteristics

- ✅ **Leverages HMR paradigm**: Uses proven weak perspective model
- ✅ **Per-camera supervision**: Can supervise at multiple stages
- ✅ **More interpretable**: Clear per-camera predictions
- ✅ **Explicit calibration use**: Uses intrinsics and extrinsics
- ⚠️ **Requires bbox**: Needs bounding box information
- ⚠️ **More complex**: Additional conversion steps

### When to Use

- When camera calibration is very accurate
- When you want per-camera supervision
- For better interpretability and debugging
- When following HMR/CLIFF-style approaches

### Configuration

```python
config = MVHMRConfig(
    camera_prediction_mode="weak_perspective",
    # ... other params
)
```

### Required Inputs

```python
output = camera_head(
    tokens=tokens,          # (P, L, C, N, D)
    bbx_xys=bbx_xys,       # (P, L, C, 3) - required!
    K=intrinsics,          # (P, L, C, 3, 3) - required!
    extrinsics=extrinsics, # (P, L, C, 3, 4) - required!
)
```

---

## Comparison Table

| Aspect | World Direct | Weak Perspective |
|--------|-------------|------------------|
| **Complexity** | Low | Medium |
| **Interpretability** | Medium | High |
| **Calibration Dependency** | Low | High |
| **Per-camera outputs** | ❌ | ✅ |
| **Bounding box required** | ❌ | ✅ |
| **HMR compatibility** | ❌ | ✅ |
| **Multi-view fusion** | Before prediction | After conversion |
| **Supervision points** | 1 (world only) | 3 (weak cam, camera, world) |

---

## Output Comparison

### World Direct Output

```python
{
    "transl_w": (P, L, 3),           # Final world translation
    "per_view_transl": (P, L, C, 3), # Per-view world predictions
}
```

### Weak Perspective Output

```python
{
    "transl_w": (P, L, 3),           # Final world translation
    "weak_cam": (P, L, C, 3),        # Weak perspective params (s, tx, ty)
    "transl_c": (P, L, C, 3),        # Camera-space translation
    "transl_w_per_cam": (P, L, C, 3) # World-space translation per camera
}
```

---

## Loss Function Integration

Both modes produce `transl_w`, so the primary loss is identical:

```python
# Primary supervision (both modes)
loss_transl = MSE(pred["transl_w"], gt["transl_w"])
```

### Additional Supervision for Weak Perspective

You can add intermediate losses:

```python
# Per-camera supervision
if mode == "weak_perspective":
    # Option 1: Supervise weak camera parameters
    gt_weak_cam = get_a_pred_cam(gt_transl_c, bbx_xys, K)
    loss_weak_cam = MSE(pred["weak_cam"], gt_weak_cam)
    
    # Option 2: Supervise camera-space translation
    loss_transl_c = MSE(pred["transl_c"], gt_transl_c)
    
    # Option 3: Supervise per-camera world translation
    loss_transl_w_per_cam = MSE(pred["transl_w_per_cam"], gt_transl_w)
    
    total_loss = loss_transl + 0.5 * loss_transl_c + 0.3 * loss_weak_cam
```

---

## Switching Between Modes

Simply change the config parameter:

```python
# Train with world_direct
config = MVHMRConfig(camera_prediction_mode="world_direct")
model = MVHMR(config)

# Train with weak_perspective  
config = MVHMRConfig(camera_prediction_mode="weak_perspective")
model = MVHMR(config)
```

The model architecture remains compatible, only the camera head changes.

---

## Recommendations

### Use **World Direct** if

- 🎯 You want simplicity
- 🎯 Camera calibration might be noisy
- 🎯 You care most about final world-space accuracy
- 🎯 You don't need per-camera interpretability

### Use **Weak Perspective** if

- 🎯 You want to follow HMR/CLIFF paradigm
- 🎯 Camera calibration is very accurate
- 🎯 You want intermediate supervision options
- 🎯 You need debugging/visualization of per-camera predictions
- 🎯 You're building on existing weak perspective work

### Experiment with **Both** if

- 🎯 You're unsure which works better for your dataset
- 🎯 You want to ablate multi-view fusion strategies
- 🎯 You're publishing research comparing approaches

---

## Implementation Details

### Temporal Consistency

Both modes support optional temporal smoothing:

```python
config = MVHMRConfig(
    temporal_consistency=True,
    temporal_kernel_size=5,  # Smooth over 5 frames
)
```

### View Aggregation

- **World Direct**: Learned attention before prediction
- **Weak Perspective**: Simple mean after world conversion
  - Could enhance with learned attention in future

### Coordinate Systems

- **World**: Arbitrary world coordinate system (dataset-specific)
- **Camera**: Standard camera coordinates (Z forward, Y down, X right)
- **Weak Perspective**: Image-space normalized coordinates

---

## Future Enhancements

1. **Hybrid Mode**: Predict both and ensemble
2. **Learned Aggregation**: Use attention for weak_perspective world fusion
3. **Uncertainty Weighting**: Weight cameras by prediction confidence
4. **Multi-Stage Loss**: Supervise at all stages with learnable weights
