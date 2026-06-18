# MAMMA Optimization Losses

Reference: `/home/g1jruiz/mamma/optimization/losses/losses.py` and `utils/optimization.py`.

---

## Per-body losses (`loss_functions`)

### Reprojection

**`reproj_loss`** — 2D landmark reprojection.
Projects 3D vertices/joints into each camera and penalises pixel deviation.
Supports four robust kernels selectable per stage:

| Kernel | Notes |
|---|---|
| `mse` | Standard L2 |
| `tukey` | Hard threshold at δ=40 px — outliers get constant cost |
| `huber` | Soft threshold at δ=6 px |
| `geman_mcclure` | Dynamic covariance scaling; σ clipped to [1, 50] px |

Uncertainty (σ per landmark) is read from the 3rd channel of the 2D prediction and used to scale residuals.

**`hand_reproj_loss`** — same kernel applied to hand joint 2D predictions (42 hand keypoints).

**`l2_loss_3d_points`** — L2 between predicted 3D joints and triangulated 3D points (used after triangulation stage).

---

### Temporal smoothness

**`pts3d_temp_loss`** — translation velocity on 3D joint positions.

```
loss = weights * mean(|t_t - t_{t-1}|) + 5 * weights * mean(|t_t - t_{t-1}|[large])
```
Extra 5× penalty for displacements above 2 cm. Sharper than pure L2.

**`temp_pose_loss`** — SO(3) geodesic velocity on body pose (the main pose smoothness loss).

```
diff_t = R_t @ R_{t+d}^T        # should be identity if no motion
loss = 5 * weights * mean(||diff_t - I||_2)
```

Called at **two distances simultaneously** for multi-scale smoothness:
- `distance=1` (frame-to-frame, weight=w)
- `distance=3` (3-frame stride, weight=5w)

Operates in SO(3) rotation matrix space — parameterisation-agnostic, unlike axis-angle delta.

**`angular_acceleration_loss`** — SO(3) angular acceleration on body pose.

```
v_t   = so3_log(R_t^T @ R_{t+1})      # angular velocity (axis-angle)
a_t   = (v_{t+1} - v_t) / dt^2        # angular acceleration
loss  = weights * mean(a_t^2)
```

Second derivative in rotation space — stronger smoothness constraint than velocity alone.

**`acceleration_loss`** — standard second-difference on 3D joint/vertex positions.

```
a_t = x_{t+2} + x_t - 2*x_{t+1}
loss = weights * mean(a_t^2)
```

Used on both body joints (`acceleration_loss`) and hand joints (`hand_acceleration_loss`).

**`hand_pts3d_temp_loss`** — translation velocity applied to hand joints (same form as `pts3d_temp_loss`).

**`rot_consistency_loss`** — quaternion hemisphere consistency between consecutive frames.

```python
quat_dot_product = (q_t * q_{t+1}).sum(-1)          # scalar in [-1, 1] per joint
loss = weight * clamp(-quat_dot_product, min=0).abs().sum()
```

**Background.** Unit quaternions double-cover SO(3): both `q` and `-q` represent the exact same
rotation. Given a sequence of poses, the optimizer is free to choose either representative for each
frame independently. If it picks `q` at frame t and `-q` at frame t+1, the underlying rotation
hasn't changed, but the quaternion has jumped to the antipodal point on the 4-sphere.

The dot product between two unit quaternions equals `cos(α/2)` where α is the angle of the
relative rotation `R_t^{-1} R_{t+1}`:

| `q_t · q_{t+1}` | Meaning |
|---|---|
| +1 | No rotation change (same quaternion, same hemisphere) |
| 0 | Relative rotation of 180° |
| -1 | Antipodal flip (same rotation, opposite hemisphere) **or** relative rotation of 360° |

`clamp(-dot, min=0)` is zero when the dot product is positive (quaternions in the same hemisphere,
relative rotation < 180°) and grows linearly once it goes negative. This penalises two distinct
failure modes:

1. **Antipodal sign flips** — the optimizer flips `q → -q` between frames purely as a
   reparameterisation artifact. The rotation is unchanged but any quaternion-space operation
   (slerp, finite differences, downstream losses) sees a discontinuity.

2. **Large instantaneous rotations** (> 180°) — physically implausible for body joints over one
   frame; their geodesic distance wraps around more than half the sphere.

This loss is **complementary** to `temp_pose_loss`: `temp_pose_loss` measures actual SO(3)
geodesic distance (how much the rotation changed) and is immune to sign flips because it works
with rotation matrices. `rot_consistency_loss` specifically catches the sign-flip pathology that
is invisible to rotation-matrix losses but can cause the optimizer to follow discontinuous
gradient paths through quaternion space.

Note: the loss uses `.sum()` rather than `.mean()`, so it scales linearly with the number of
joints — factor this in when tuning the weight.

---

### Pose priors

**`rotation_prior_loss`** — L2 regulariser toward zero rotation:

```
loss = weight * mean(joint_angles^2)
```

Applied separately to body (`rotation_prior_loss`) and hand axes (`rotation_prior_hands_loss`, targeting x/y axes of each finger).

**`angle_prior_loss`** (SMPLifyAnglePrior) — exponential penalty on anatomically impossible bending:
- Left elbow (idx 55): must not bend positive
- Right elbow (idx 58): must not bend negative
- Left knee (idx 12): must not bend negative
- Right knee (idx 15): must not bend negative

**`body_shape_prior_loss`** — L2 on shape betas toward neutral shape:

```
loss = weight * mean(betas^2)
```

---

### SDF (intra-body self-intersection)

**`sdf_loss`** (`batch_multi_sdf_loss`) — per-body self-intersection via signed distance field.
Uses per-body-part `.ply` meshes to partition the SMPL-X surface into segments and
penalises mutual penetration between parts of the same body.

---

## Multi-person losses (`loss_functions_multi_people`)

**`intersection_loss`** (`multi_people_sdf_loss`) — inter-body repulsion.
For each ordered pair of people, uses bounding-box IoU to gate expensive SDF calls.
Penalises penetration with: `relu(-margin - min_dist[inside])^2`.
The first `ignore_first_t_frames` frames are skipped (warmup).

**`visibility_loss`** — pushes occluded body vertices behind the camera plane for cameras where
the vertex is marked as invisible (visibility < 0.7). Prevents bodies from floating in
front of cameras that cannot see them.

---

## MV-HMR postprocessing (`postprocessing.py`) — current state

For comparison, the losses currently active in our gradient-based postprocessing:

| Loss | Formula | Notes |
|---|---|---|
| `loss_kp` | GMOF reprojection, 12 body joints | Normalized by bbox size |
| `loss_contact` | Velocity of 6 foot/wrist joints, weighted by static confidence | Encourages zero velocity when contact predicted |
| `loss_smooth` | Translation velocity + acceleration | **Translation only — no pose smoothness** |
| `loss_interpen` | SDF repulsion, `relu(-2mm - d)^2` | Only active for final `sdf_iters` steps |

### What is missing relative to MAMMA

- **No pose temporal smoothness** — `temp_pose_loss` (SO(3) geodesic) and `angular_acceleration_loss` are absent. During SDF correction, body pose is free to jump arbitrarily between frames, which produces the observed abrupt mesh motion.
- **No rotation prior** — body pose can drift far from plausible values when SDF pushes hard.
- **No hand temporal smoothness** — hand deltas are unconstrained in time.

The highest-priority addition is `temp_pose_loss` on `pose_init + pose_delta` at distances 1 and 3, scaled by `sdf_smooth_scale` during SDF iterations.
