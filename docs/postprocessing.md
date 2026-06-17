# Contact-Based Postprocessing for World-Space Trajectory Refinement

After a model predicts SMPL-X pose and world-space translation, the person's feet may visibly slide on the ground — the network has no explicit mechanism to enforce that planted joints remain still. Contact-based postprocessing addresses this by using predicted per-joint contact probabilities to refine the trajectory after the forward pass.

Two methods are surveyed here: the closed-form approach from **GVHMR** (implemented in this repo) and the gradient-based approach from **PromptHMR**.

---

## Shared Foundation: Contact Confidence Prediction

Both methods share the same contact head design. A small MLP is added on top of the temporal decoder's output token to predict, for each frame, the probability that each of 6 contact joints is stationary:

```
latent (*, 512) → MLP → static_conf_logits (*, 6)
```

The 6 joints are: **L_Ankle (7), L_Foot (10), R_Ankle (8), R_Foot (11), L_Wrist (20), R_Wrist (21)**.

Ground-truth contact labels are derived from GT world-space joints via velocity thresholding:

```
velocity[t] = ||j3d[t] - j3d[t-1]|| / dt      (dt ≈ 0.033 s at 30 fps)
label[t] = 1  if velocity < 0.25 m/s  (stationary)
           0  otherwise                (moving)
```

The head is trained with binary cross-entropy loss against these labels.

---

## Method 1 — GVHMR: Closed-Form Trajectory Correction

**Source:** `src/utils/postprocess.py::pp_static_joint`

This is a fast, feed-forward correction that runs in a single pass with no optimization loop.

### Step 1: Forward Kinematics

Run FK on the predicted global SMPL-X parameters to get world-space positions of the 6 contact joints across the sequence:

```
j3d[t] = FK(pose[t], shape, transl[t])     →  (P, L, 6, 3)
```

### Step 2: Measure frame-to-frame displacement

For a perfectly stationary joint, its world-space displacement between consecutive frames should be zero. Compute the actual displacement:

```
disp[t] = j3d[t] - j3d[t-1]               →  (P, L-1, 6, 3)
```

Any non-zero `disp` for a contact joint is "foot sliding" — the error we want to correct.

### Step 3: Weight displacements by static confidence

Not all joints are planted at every frame. Use the predicted logits to select only the planted ones. Joints with logit < 0 (predicted as moving) are masked out by setting their logit to −1e6 before softmax, effectively giving them zero weight:

```
weights = softmax(logits, dim=joints)       # (P, L-1, 6) — attends to most-static joint
net_disp[t] = Σ_j  weights[t,j] * disp[t,j]   →  (P, L-1, 3)
```

If no joint in a transition has a positive logit, `net_disp[t] = 0` and that frame is skipped.

### Step 4: Subtract sliding from the trajectory

The net displacement represents how much the "planted" joints are incorrectly moving. Subtract it from the predicted root displacement and rebuild the trajectory via cumulative sum:

```
new_disp[t]   = pred_disp[t] - net_disp[t]
post_transl   = cumsum([transl[0], new_disp[0], new_disp[1], ...])
```

Then Gaussian-smooth the x and z axes (horizontal plane) to remove jitter. The y axis (height) is not smoothed, preserving vertical dynamics.

### Step 5: Ground alignment

Shift the trajectory vertically so the lowest predicted joint height is at y = 0 (ground plane):

```
ground_y = min over all (frames × joints) of post_j3d[..., 1]
post_transl[..., 1] -= ground_y
```

### Optional extension: IK body pose correction (`process_ik`)

After correcting the root translation, the predicted joint angles may no longer place the feet at the correct ground positions. The IK step fixes this:

1. **Build pinned targets** by rolling forward through the sequence. For each contact joint, the target position for frame `t` blends between the previous frame's target (if the joint was planted) and the current FK position (if it was moving):
   ```
   target[t] = conf[t-1] * target[t-1] + (1 - conf[t-1]) * fk_pos[t]
   ```
   This accumulates a stable world position for joints that remain in contact across multiple frames.

2. **CCD Inverse Kinematics** solves for joint angles that place each end-effector at its pinned target. It iterates over 4 kinematic chains (left leg, right leg, left arm, right arm), walking from end-effector to root and rotating each joint to minimize end-effector error. Two passes (`max_iter=2`) are sufficient for a light correction.

3. The updated rotation matrices are converted back to axis-angle body pose.

### Characteristics

| Property | Value |
|---|---|
| Optimization loop | No — single forward pass |
| Runtime | Milliseconds |
| Uses 2D observations | No |
| Corrects | Root translation (+ optionally body pose via IK) |
| Assumptions | Static joints have zero world-space velocity |

---

## Method 2 — PromptHMR: Gradient-Based Joint Optimization

**Source:** `PromptHMR/pipeline/postprocessing.py::post_optimization`

This is a test-time optimization that runs 1000 steps of Adam to jointly refine translation and optionally the camera parameters.

### Optimized variables

- `transl` — a **residual** translation offset initialized to zero, added on top of the initial predicted translation. The initial prediction is frozen; only the correction is learned.
- Optionally: `cam_height_offset` (scalar vertical camera shift) and `cam_init_r6d` (a global camera rotation correction in 6D representation).

### Loss terms

**1. 2D reprojection loss** (weight `loss_kp_w`, default 0.5)

Projects world-space joints through the camera into pixel space and compares against detected 2D keypoints using the robust Geman-McClure error function, which down-weights large outlier errors:

```
gmof(x) = σ² x² / (σ² + x²)         (saturates for large errors)
loss_kp = gmof(projected - detected) / bbox_height
```

Only high-confidence keypoint detections (`conf > 0.9`) contribute, and the loss is normalized by bounding box height to be scale-invariant. This term anchors the trajectory to image evidence.

**2. Trajectory smoothness** (weight 0.25 each)

Two complementary terms penalize non-smooth motion:
- *Velocity smoothness:* `||transl[t] - transl[t-1]||² × fps²`
- *Acceleration smoothness:* `||transl[t-1] - 2·transl[t] + transl[t+1]|| × fps²`

**3. Contact velocity loss** (weight 1000)

For contact joints, the squared world-space velocity is multiplied by the contact confidence, forcing high-confidence contact joints to stay still:

```
loss_contact_vel = Σ_t Σ_j  conf[t,j] × ||j_world[t] - j_world[t-1]||²
```

The high weight (1000) makes this the dominant term whenever a joint has high contact confidence.

**4. Contact height loss** (weight 10)

Planted joints are pulled toward a fixed floor height of `y = 0.08 m` (approximate ankle height), weighted by contact confidence:

```
loss_contact_height = Σ_t Σ_j  conf[t,j] × |j_world[t, y] - 0.08|
```

**5. Floor penetration loss** (weight 100)

All body joints are penalized for going below the floor via a one-sided `relu(-y)` penalty, preventing physically implausible underground poses.

### Camera refinement (optional)

When `cfg.run_post_opt_cam=True`, the camera height and orientation are also optimized. After convergence, the corrected `Rcw` and `Tcw` are written back to the results, making the camera consistent with the refined body trajectory.

### Characteristics

| Property | Value |
|---|---|
| Optimization loop | Yes — 1000 Adam steps |
| Runtime | Seconds per sequence |
| Uses 2D observations | Yes — reprojection to detected keypoints |
| Corrects | Translation, optionally camera pose |
| Assumptions | Accurate camera model; reliable 2D detections |

---

## Comparison

| | GVHMR (closed-form) | PromptHMR (optimization) |
|---|---|---|
| **Core mechanism** | Subtract measured sliding from static joints | Minimize multi-term loss via gradient descent |
| **Speed** | Fast (~ms) | Slow (~seconds, 1000 Adam steps) |
| **2D keypoint reprojection** | Not used | Yes — primary translation anchor |
| **Contact signal role** | Weights the sliding correction | Weights velocity and height loss terms |
| **Floor constraint** | Implicit (shift by min-y) | Explicit `relu(-y)` penalty + target height 0.08 m |
| **Camera refinement** | No | Optional (height offset + rotation) |
| **Trajectory smoothness** | Gaussian smooth of x/z | Velocity + acceleration loss |
| **Body pose correction** | Optional via CCD-IK | Not included |
| **Requires detections at eval** | No | Yes (2D keypoints with confidence) |
| **Suitable for training-loop val** | Yes (negligible overhead) | No (too slow) |
| Time Taken (92 sequences) | 10 s | 8 min (1000iter), 1m 35s (200iter), 2min 15s (200iter + interpen), 50s (100iter)

### When to use which

**GVHMR's closed-form correction** is the right default: it is fast enough to run during evaluation loops, requires no additional inputs beyond the model's own predictions, and consistently reduces foot sliding. This is what is implemented in this repo.

**PromptHMR's optimization** is the stronger method when inference time is not a constraint and reliable 2D keypoint detections are available. The reprojection term provides a global anchor that can correct large trajectory errors, not just local sliding — at the cost of running a full optimization per sequence. The camera refinement is particularly useful for monocular settings where the camera pose estimate may itself be noisy.
