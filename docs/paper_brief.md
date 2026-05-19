# MV-HMR: Paper Brief for Writing Sessions

This document is intended to brief future Claude sessions on the full context of the MV-HMR project, its technical contributions, and the target paper structure. It should be read before drafting any section of the paper.

---

## 1. Project Overview

**MV-HMR** (Multi-View Human Mesh Recovery from Video) is a system that estimates 3D human body shape and pose — specifically SMPL-X parameters — from synchronized multi-camera video. The core input is 2D keypoint detections across cameras and frames; the output is a temporally coherent sequence of SMPL-X meshes in world space.

**Task formulation:**
- Input: 2D keypoints `(P, L, C, 17, 3)` (with confidence), camera parameters (intrinsics K, extrinsics E), and pre-extracted image features `(P, L, C, 1024)`.
- Output: SMPL-X parameters — body pose (54 joints in 6D rotation), betas (shape), expression, and world-space pelvis translation — for `P` people over `L` frames.
- Tensor layout throughout: `(P, L, C, ...)` — people, frames, cameras.

**Key design choices:**
- No image backbone at inference: image features are pre-extracted (ViT/CLIFF-style).
- Weak-perspective camera model for translation.
- 6D continuous rotation representation throughout; axis-angle only at SMPL-X eval forward pass.
- Per-camera prediction averaged across views; world-space alignment via camera extrinsics.

---

## 2. Architecture

### 2.1 Encoder

Three parallel MLPs project the three input modalities to a shared 512-D embedding space:

- **Keypoint encoder:** `(P, L, C, 17×3) → (P, L, C, 512)`. Takes the full (x, y, confidence) triplet per joint concatenated into a 51-D vector. This joint early-fusion (option B, validated experimentally) lets the MLP learn interactions between position and reliability within the same projection.
- **CLIFF camera encoder:** `(P, L, C, 3) → (P, L, C, 512)`. Encodes the weak-perspective camera parameters from CLIFF.
- **Image feature encoder:** LayerNorm + MLP, `(P, L, C, 1024) → (P, L, C, 512)`.

Query token = keypoint_token + cliff_token. Context = image_token. These are kept separate at the encoder output and fused at the decoder input.

### 2.2 Decoder: The MVV Block (Core Contribution)

The decoder is a stack of 6 **MVVScanDecoderLayer** layers. Each layer applies:
1. LayerNorm → **SS2D_MVV** → residual
2. LayerNorm → FFN → residual

**SS2D_MVV** (the key module) processes tokens on the `(L, C)` — frames × cameras — grid using a selective state-space model (SSM) with four domain-specific scan patterns:

#### Scan Patterns (CrossScan_MVV)

The `(P, L, C, D)` input is permuted to `(P, D, L, C)` and flattened into four 1-D sequences of length `S = L × C`:

| Pattern | Order | Captures |
|---------|-------|----------|
| 0: View-sweep | Row-major: `f0c0, f0c1, ..., f1c0, ...` | Within-frame cross-view context (frame → cameras) |
| 1: Temporal-sweep | Col-major: `c0f0, c0f1, ..., c1f0, ...` | Within-camera temporal context (camera → frames) |
| 2: Zigzag | Even cameras forward in time, odd cameras backward | Cross-camera temporal transitions, diagonal context |
| 3: Reverse view-sweep | Reverse of pattern 0 | Right-context for pattern 0 |

Four independent SSMs run in parallel (one per scan direction). CrossMerge sums the four output sequences back onto the `(L, C)` grid.

**Why four patterns:** An SSM can only look backwards in the sequence it is given. By presenting the grid in four orderings, every token receives "left-context" from four directions — temporal (both cameras), spatial (within frame, in both directions), and diagonal — which together approximate full 2D context at linear cost.

#### Selective Scan (S6/Mamba core)

The SSM recurrence at each position `i` in the sequence:

```
h[i] = exp(Δ[i] · A) · h[i-1]  +  B[i] · x[i]
y[i] = C[i] · h[i]  +  D · x[i]
```

- `A`: learned decay matrix (not input-dependent). Controls long-range forgetting.
- `Δ` (delta): input-dependent step size. Large Δ → rapid state transition (emphasise current token). Small Δ → preserve history.
- `B`: input-dependent input gate. Controls how strongly the current token writes into the hidden state.
- `C`: input-dependent output gate. Controls how much the hidden state contributes to the output.
- `D`: skip connection.

Parameters Δ, B, C are all computed from the current token `x[i]` via a linear projection, making the scan "selective" (Mamba, Gu & Dao 2023).

#### Confidence-Modulated B Matrix (Novel Contribution)

A per-position mean keypoint confidence score `conf_score ∈ [0,1]` of shape `(P, L, C)` is computed in the encoder from the detected keypoint confidences:

```python
conf_score = keypoints[..., 2].mean(dim=-1)   # (P, L, C)
```

This is threaded through the decoder and, inside `_forward_core`, used to scale the B matrices before the selective scan:

```python
conf_flat = conf_score.reshape(P, L*C).view(P, 1, 1, S).to(Bs.dtype)
Bs = Bs * conf_flat   # (P, K, d_state, S)
```

**Motivation:** Low-confidence camera-frame positions (heavy occlusion, detector failure) write less into the SSM hidden state. High-confidence positions update the state normally. Crucially, information still *passes through* low-confidence positions via the recurrent dynamics — the state `h` continues to evolve — but the unreliable observation has a proportionally reduced influence. This is the correct inductive bias: an unreliable detection should not corrupt the accumulated temporal-spatial context.

**Implementation note:** The scaling must be cast to `Bs.dtype` (fp16/bf16 in mixed precision) before multiplication to avoid a CUDA kernel dtype assertion in the Mamba selective scan.

#### Gating

After `_forward_core`, the SSM output `y` is element-wise multiplied by a SiLU-activated gate `z`:
```
y = y * SiLU(z)
```
Both `y` and `z` come from splitting the in-projection `in_proj(x)` into two halves. This is standard Mamba gating and improves expressiveness over a plain linear SSM.

A depthwise 2D convolution on the `(L, C)` grid is applied before the scan — this provides local spatial mixing before the long-range SSM pass.

### 2.3 Optional Multi-Person Stage (MVMP)

When `decoder_type = mvmp_mvv_scan`, a single-layer multi-person attention block (MVMPDecoder) precedes the MVV stack. It enables cross-person interactions within each frame before the temporal-spatial SSM scan. The fused token is then passed to the MVV stack with a zero context tensor (to avoid double-adding image features).

### 2.4 Prediction Heads

#### ViewPersonAggregator
Cross-attention that reduces the camera dimension: `(P, L, C, 512) → (P, L, 512)`. A single learned query attends over the C camera tokens per person per frame using `F.scaled_dot_product_attention`. The validity mask (which cameras are valid for that person) is injected as an additive attention bias (`-inf` for invalid cameras), so invalid cameras contribute zero to the aggregated token.

#### SMPLXHead
From the aggregated `(P, L, 512)` tokens:
- **Betas head:** MLP → `(P, 10)` (mean over L for temporal stability).
- **Body pose head:** MLP → `(P, L, 54×6)`.
- **Global orient head:** Applied to *pre-aggregation* tokens `(P, L, C, 512)` — predicts per-camera orientation in camera space, transforms to world space using extrinsics, then masked-mean over valid cameras.
- **Expression head:** MLP → `(P, L, 10)`.

#### CameraHead
Predicts weak-perspective camera parameters per view → converts to world-space translation → masked-mean over valid cameras.

---

## 3. Training Details

- **Datasets:** Harmony4D (20 cams, multi-person, 6 subsampled), H36M (4 cams, single person), CHI3D (4 cams, 2 people, train only), EgoHumans (egocentric, multi-person).
- **Loss:** Weighted sum of: root-aligned joints in camera space, root-aligned joints in world space, 2D reprojection joints and vertices, world translation MSE, global orientation, betas, body pose (6D).
- **Optimizer:** AdamWScheduleFree (lr=1e-3, warmup=100 steps).
- **Scheduler:** MultiStepLR, milestones [200, 350], γ=0.5.
- **Infrastructure:** HuggingFace Accelerate, fp16 mixed precision, multi-GPU.
- **Chunked sequences:** chunk_size=100, stride=100.

---

## 4. Key Design Decisions (Motivate in Paper)

1. **SSM over Transformer for the decoder:** O(LC) vs O((LC)²). At 100 frames × 6 cameras = 600 tokens, attention is 600² = 360K operations per layer. SSM is 600. Enables longer sequences without memory explosion.
2. **Domain-specific scan patterns over generic 2D scan:** Generic VMamba uses horizontal/vertical scans of an image grid. Our grid is `(L, C)` — frames × cameras — with very different semantics (temporal continuity vs. camera viewpoint). Row-major = frame-first (view sweep), column-major = camera-first (temporal sweep), zigzag = cross-camera temporal transitions. Generic scans would conflate these two fundamentally different axes.
3. **Confidence modulation of B (not additive fusion):** Prior approaches (option A) encoded confidence as a separate 512-D token and summed it to the query token. This proved worse than the baseline. The B-matrix scaling acts at the mechanism level: it directly controls *how much* an observation updates the model's belief, rather than mixing confidence into the representation space where it may interfere with positional information.
4. **Early fusion of confidence with keypoints (option B):** Concatenating (x, y, conf) before the keypoint MLP lets the network learn that a high-confidence detection at position (x, y) is fundamentally different from a low-confidence one at the same position. This outperforms separate encoding + summation.

---

## 5. Paper Structure

### 1. Introduction (~1 page)

- Hook: recovering 3D human pose and shape from video is a long-standing problem; multi-camera setups are increasingly available (sports, clinical, AR/VR, egocentric capture).
- Gap: most HMR methods are single-camera, single-frame, or at best single-camera video. Multi-view temporal methods tend to use attention, which scales quadratically with the number of (frame, camera) pairs.
- Contributions (bullet list):
  1. MV-HMR: a unified architecture for multi-view, multi-person, video HMR.
  2. MVV block: a domain-specific multi-view SSM decoder with four scan patterns tailored to the (frames × cameras) grid, achieving linear complexity in the number of (frame, camera) tokens.
  3. Confidence-modulated B-matrix scaling: a principled mechanism for injecting 2D detection reliability directly into the SSM state update, without corrupting the positional embedding.
  4. Strong results on Harmony4D, H36M, CHI3D, EgoHumans.

### 2. Related Work (~1.5 pages)

#### 2.1 Single-View HMR
- Parametric body models: SMPL (Loper et al. 2015), SMPL-X (Pavlakos et al. 2019).
- Regression-based: HMR (Kanazawa et al. 2018), SPIN, PyMAF, CLIFF.
- Transformer-based: METRO, FastMETRO, TokenHMR.
- Video HMR: VIBE, TCMR, MotionBERT, WHAM — temporal modelling of single-camera sequences.

#### 2.2 Multi-View HMR
- Classic multi-view triangulation pipelines.
- Learning-based: MVN, EasyMocap, SPEC, multi-view transformers.
- Attention-based cross-view fusion: cross-view attention, epipolar transformers.
- Limitation: all attention-based methods are O((LC)²).

#### 2.3 State Space Models for Vision
- S4 (Gu et al. 2021), Mamba (Gu & Dao 2023): selective SSM with input-dependent Δ, B, C.
- Vision Mamba, VMamba: 2D scanning for image understanding — generic row/col scans.
- Hamba (single-view HMR with Mamba): replaces temporal attention with SSM for video HMR. Motivates using Mamba in body pose estimation.
- Our departure: domain-specific 2D scan patterns for (frames × cameras) grids, and confidence-modulated state updates.

#### 2.4 Keypoint Confidence in Pose Estimation
- Visibility-aware methods: masking, hard gating.
- Soft weighting in attention: additive bias to logits.
- Our approach: directly modulate the SSM input-to-state gate (B matrix) — a mechanism-level intervention rather than a representation-level one.

### 3. Methodology (~3 pages)

#### 3.1 Problem Formulation
- Notation: P people, L frames, C cameras.
- Input/output specification.
- SMPL-X body model brief.

#### 3.2 Preliminaries: State Space Models and Mamba

**S4/SSM:**
The continuous-time state space model maps an input signal `u(t)` to output `y(t)` via hidden state `h(t)`:
```
h'(t) = A h(t) + B u(t)
y(t)  = C h(t) + D u(t)
```
Discretised with step size Δ using zero-order hold:
```
h[i] = Ā h[i-1] + B̄ u[i],   Ā = exp(Δ A),   B̄ = (Δ A)^{-1}(Ā - I) Δ B
y[i] = C h[i] + D u[i]
```

**Selective SSM (Mamba):** Gu & Dao (2023) make Δ, B, C input-dependent (computed from `u[i]` via a linear projection), breaking the time-invariance of S4. This allows the model to selectively remember or forget based on content. The hardware-efficient parallel scan algorithm computes all `h[i]` in O(L) time and O(L) memory.

**Vision Mamba / VMamba:** Applied the SSM to 2D image tokens by serialising the spatial grid into 1D sequences using multiple scan orderings (horizontal, vertical, and their reverses), then merging outputs. Demonstrates that SSMs can match or exceed attention on 2D visual tasks while remaining linear in sequence length.

#### 3.3 Encoder

Describe keypoint early fusion (concat x,y,conf → MLP), CLIFF camera encoder, image feature encoder. Query/context split.

#### 3.4 MVV Block (Main Contribution)

Full description of CrossScan_MVV, the four scan patterns and their semantics, CrossMerge, and the full SS2D_MVV forward pass. Include a figure: a 3×4 grid (frames × cameras) with arrows showing each scan pattern.

**Confidence-modulated B matrix:** Derive from the Mamba update equation why scaling B is the right place to inject confidence. Show the formula. State the dtype requirement for mixed precision.

Describe MVVScanDecoderLayer (norm → SS2D_MVV → residual → norm → FFN → residual) and the full decoder stack.

#### 3.5 Multi-Person Attention (MVMP)

Brief description of the cross-person attention stage that precedes the MVV stack.

#### 3.6 Prediction Heads

ViewPersonAggregator, SMPLXHead, CameraHead. Note the per-camera global orientation prediction (before aggregation) as a design choice that preserves view-dependent pose information longer.

#### 3.7 Training

Loss terms, datasets, optimiser, infrastructure.

### 4. Experiments (~2 pages)

#### 4.1 Datasets and Metrics
- **Harmony4D:** multi-person, 20 cameras (6 subsampled), outdoor/indoor, train/val.
- **H36M:** single-person, 4 cameras, indoor, train/val.
- **CHI3D:** 2-person interaction, 4 cameras, train only.
- **EgoHumans:** egocentric, multi-person, variable cameras.
- Metrics: MPJPE, PA-MPJPE, PVE (camera space, pelvis-aligned), acceleration error, MP-PA-MPJPE, inter-person root distance error.

#### 4.2 Implementation Details
- embedding_dim=512, decoder_layers=6, num_heads=8, mamba_d_state=16, ssm_ratio=2.0.
- chunk_size=100, stride=100.
- Python/PyTorch, Accelerate, fp16, AdamWScheduleFree.

#### 4.3 Comparison with State of the Art
- Compare against: CLIFF (single-view baseline), MotionBERT, WHAM, EasyMocap-style multi-view.
- Main table: MPJPE / PA-MPJPE / PVE on H36M and Harmony4D val.
- Multi-person table: MP-PA-MPJPE and inter-dist on Harmony4D.

#### 4.4 Ablation Study
Ordered by importance:
1. **Decoder type:** transformer vs. mvv_scan vs. mvmp_mvv_scan — justifies the MVV block.
2. **Confidence integration:**
   - No confidence (baseline)
   - Additive conf_encoder (option A — worse)
   - Early concatenation (option B — current best for encoder)
   - B-matrix scaling (option D — SSM-level, orthogonal to B)
3. **Scan patterns:** remove each pattern one at a time — shows each contributes.
4. **Number of cameras:** subsample 2/3/4/6 cameras — shows robustness.
5. **Sequence length:** vary chunk_size — shows temporal benefit.

#### 4.5 Qualitative Results
- Visualise predicted meshes overlaid on multi-view images.
- Show temporal smoothness (acceleration metric) vs. per-frame methods.
- Show cross-view consistency.

---

## 6. Technical Details for the Writing Session

### Codebase Structure
```
src/models/mvhmr.py          — MVHMR, Encoder, MainDecoder, PredictionHeads
src/models/decoders/mvv.py   — SS2D_MVV, CrossScan_MVV, CrossMerge_MVV, MVVScanDecoder
src/models/decoders/mvrope.py — Alternative transformer decoder (baseline)
src/models/decoders/mvmp.py  — Multi-person attention block
src/models/heads/smplx.py    — ViewPersonAggregator, SMPLXHead
src/models/heads/camera.py   — CameraHead
src/smplx_loss.py            — Full loss function
src/metrics.py               — SMPLMetric (MPJPE, PA-MPJPE, PVE, accel, MP-PA-MPJPE, inter-dist)
src/datasets/harmony4d.py    — Harmony4D dataset
src/datasets/h36m.py         — H36M dataset
src/datasets/chi3d.py        — CHI3D dataset
src/datasets/egohumans.py    — EgoHumans dataset (new)
src/configs/train.yaml       — All hyperparameters and loss weights
```

### Key Hyperparameters (from train.yaml)
| Parameter | Value |
|-----------|-------|
| embedding_dim | 512 |
| decoder_layers | 6 |
| num_heads | 8 |
| mamba_d_state | 16 |
| mamba_d_conv | 4 |
| ssm_ratio | 2.0 |
| decoder_type | mvmp_mvv_scan |
| lr | 1e-3 |
| warmup_steps | 100 |
| chunk_size | 100 |
| stride | 100 |

### Loss Weights (key ones)
| Loss | Weight |
|------|--------|
| ra_joints_c (camera space) | 100 |
| ra_verts_c | 100 |
| joints_w (world space) | 100 |
| joints_2d (reprojection) | 10 |
| verts_2d | 10 |
| transl_w | 1 |
| global_orient_w / _c | 10 each |
| betas | 10 |
| pose | 10 |

### Relevant Prior Work to Cite
- SMPL: Loper et al., SIGGRAPH Asia 2015.
- SMPL-X: Pavlakos et al., CVPR 2019.
- HMR: Kanazawa et al., CVPR 2018.
- CLIFF: Li et al., ECCV 2022.
- METRO: Lin et al., ICCV 2021.
- WHAM: Shin et al., CVPR 2024.
- MotionBERT: Zhu et al., ICCV 2023.
- S4: Gu et al., ICLR 2022.
- Mamba: Gu & Dao, arXiv 2023.
- VMamba: Liu et al., NeurIPS 2024.
- Vision Mamba: Zhu et al., ICML 2024.
- Hamba: (single-view Mamba HMR, the closest related work — position MV-HMR as its multi-view, multi-person extension).
- Harmony4D dataset paper.
- EasyMocap: Dong et al.
- PRoPE / MVRoPE positional encoding: cite if used in the transformer baseline.

### Figures Needed
1. **Architecture overview:** Encoder (3 MLPs) → Decoder (N × MVVScanDecoderLayer) → Heads (ViewPersonAggregator → SMPLXHead + CameraHead). Show (P,L,C,...) tensor shapes.
2. **MVV block detail:** The (L×C) grid, four scan patterns with arrows, CrossMerge summation, SS2D_MVV internals (in_proj → conv2d → CrossScan → selective_scan → CrossMerge → out_proj × gate).
3. **Confidence-modulated B:** Diagram of the Mamba recurrence showing where conf_score scales B.
4. **Qualitative results:** Multi-view overlay, temporal sequences.
5. **Ablation table / bar chart:** Confidence integration variants.
