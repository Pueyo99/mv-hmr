# MV-HMR: Multi-View Human Mesh Recovery from Video

Predicts SMPL-X body parameters from synchronized multi-camera video.
Core tensor layout throughout: `(P, L, C, ...)` — P=people, L=frames, C=cameras.

---

## Key Files

| Purpose | Path |
|---|---|
| Main model | `src/models/mvhmr.py` |
| Transformer decoder | `src/models/decoders/mvrope.py` |
| Mamba SSM decoder | `src/models/decoders/mvv.py` |
| Multi-person attn decoder | `src/models/decoders/mvmp.py` |
| SMPL-X prediction head | `src/models/heads/smplx.py` |
| Camera/translation head | `src/models/heads/camera.py` |
| MVRoPE positional encoding | `src/models/encoding/mvrope.py` |
| Training loop | `src/trainer.py` |
| Loss function | `src/smplx_loss.py` (primary), `src/loss.py` (legacy) |
| Evaluation metrics | `src/metrics.py` |
| Harmony4D dataset | `src/datasets/harmony4d.py` |
| H36M dataset | `src/datasets/h36m.py` |
| CHI3D dataset | `src/datasets/chi3d.py` |
| Train config | `src/configs/train.yaml` |
| Eval config | `src/configs/eval.yaml` |
| SMPL-X layer wrapper | `src/utils/smplx_layer.py` |
| Keypoint normalizer | `src/utils/normalize.py` |

---

## Architecture

### Forward Pass
```
Input: keypoints (P,L,C,17,3), cliffcam (P,L,C,3), imgfeat (P,L,C,1024)
       + camera params: E (extrinsics), K (intrinsics), img_size, bbx_xys

[Encoder]
  keypoints → MLP → (P,L,C,512)  ─┐ add → query_token (P,L,C,512)
  cliffcam  → MLP → (P,L,C,512)  ─┘
  imgfeat   → LN+MLP → (P,L,C,512) = context

[Decoder — one of 3 types]
  query_token + context → refined tokens (P,L,C,512)

[Heads]
  SMPLXHead  → pose (P,L,54,6) + betas (P,10) + expression (P,L,10)
  CameraHead → transl_w (P,L,3) world-space pelvis
```

### Decoder Types (set via `model.decoder_type`)
| Type | Key | Description |
|---|---|---|
| `transformer` | MVRoPEDecoder | Cross-attention with camera-aware PRoPE + temporal RoPE |
| `mvv_scan` | MVVScanDecoder | Mamba SSM with 4 scan patterns across (L,C) grid |
| `mvmp_mvv_scan` | MVMP→MVVScan | Multi-person attn per frame, then SSM temporal scan (**default**) |

### Multi-View Fusion
- **PRoPE**: camera extrinsics/intrinsics → projective matrices applied to Q/K/V
- **Per-view prediction + average**: pose/expression averaged across C after decoding
- **SSM scanning**: 4 patterns (row, col, zigzag, reverse) over (L,C) grid

---

## Datasets

| Dataset | Path | Cameras | People | Splits |
|---|---|---|---|---|
| Harmony4D | `/home/g1jruiz/harmony4d/` | 20 (subsample 6) | Multi | train, val |
| CHI3D | `/home/g1jruiz/chi3d/` | 4 | 2 | train only |
| H36M | `/home/g1jruiz/h36m/` | 4 | 1 | train, val |

All datasets use:
- Pre-extracted image features in `imgfeat/` subdirectory (1024-dim per view)
- Cached sequence lengths in `seq_lengths.json` for fast dataloader init
- Chunked sequences: default `chunk_size=100`, `stride=100` (no overlap)
- `torch_geometric.data.Data` batching via `DataLoader`

---

## Commands

```bash
# Train (uses src/configs/train.yaml)
python train.py experiment.name=my_exp

# Train with overrides
python train.py experiment.name=my_exp train.batch_size=16 datasets.train.harmony4d.enabled=true

# Resume training
python train.py experiment.name=my_exp train.resume_from=outputs/my_exp/my_exp/checkpoints/best

# Evaluate
python evaluate.py eval.checkpoint=/path/to/checkpoints/best

# Multi-GPU (via accelerate)
accelerate launch train.py experiment.name=my_exp
```

Outputs saved to: `outputs/{experiment.name}/{experiment.name}/`
Checkpoints: `outputs/{experiment.name}/{experiment.name}/checkpoints/{best,final,epoch_N,interrupted}`

---

## Loss Weights (train.yaml `weights:`)

| Key | Default | Description |
|---|---|---|
| `ra_joints_c` | 100 | Root-aligned joints in camera space |
| `ra_verts_c` | 100 | Root-aligned vertices in camera space |
| `joints_w` | 100 | Root-aligned joints in world space |
| `verts_w` | 0 | Root-aligned vertices in world space |
| `joints_2d` | 10 | 2D reprojection joints |
| `verts_2d` | 10 | 2D reprojection vertices |
| `transl_w` | 1 | World translation MSE |
| `transl_c` | 0 | Camera translation (disabled) |
| `global_orient_w` | 10 | Global orientation in world space |
| `global_orient_c` | 10 | Global orientation in camera space |
| `betas` | 10 | Shape parameters |
| `pose` | 10 | Body pose (6D rotation) |
| `iprd` | 0 | Inter-person root distance |

---

## Coordinate Systems & Conventions

- **World space**: global 3D coordinates shared across cameras
- **Camera space**: per-camera coordinates (via extrinsic R, t)
- **Pose representation**: 6D continuous rotation (not axis-angle); converted to axis-angle only for SMPL-X forward pass during evaluation
- **SMPL-X joints**: 55 joints total; evaluation uses body-only joints 0–21 (excludes jaw, eyes, hands)
- **Joint format**: COCO 17-joint keypoints as input; SMPL-X 127-joint output internally
- **Bounding box**: `bbx_xys` = (cx, cy, size) normalized; used for keypoint normalization and weak-perspective camera
- **Masking**: frame-level `(P,L)` mask + camera-level `(P,L,C)` mask for valid frames

---

## Model Config Knobs

```yaml
model:
  embedding_dim: 512       # token dimension throughout
  decoder_layers: 6
  num_heads: 8
  mlp_ratio: 4.0
  dropout: 0.1
  imgfeat_dim: 1024        # input image feature dim
  decoder_type: mvmp_mvv_scan  # or: transformer, mvv_scan
  mamba_d_state: 16        # SSM state dim
  mamba_d_conv: 4          # SSM conv width
  ssm_ratio: 2.0           # SSM inner expansion ratio
```

---

## Training Infrastructure

- **Accelerate** (HuggingFace) — multi-GPU, FP16 mixed precision
- **Optimizer**: AdamWScheduleFree (warmup_steps=100, lr=1e-3, betas=[0.95,0.999])
- **Scheduler**: MultiStepLR, milestones=[200,350], gamma=0.5
- **Early stopping**: patience=3 validation epochs without improvement (val_freq=10)
- **Wandb**: project `mv-stam-hmr`, enabled by default
- `torch.multiprocessing.set_sharing_strategy("file_system")` — prevents ancdata errors with many workers
- **Python interpreter**: `/home/g1jruiz/miniforge3/envs/mvv/bin/python` — always use this, not `python` or `python3`

---

## Evaluation Metrics (SMPLMetric)

All computed in **camera space**, **pelvis-aligned**:
- `mpjpe` — Mean Per Joint Position Error (mm)
- `pa_mpjpe` — Procrustes-Aligned MPJPE
- `pve` — Per-Vertex Error
- `accel` — Acceleration error (temporal smoothness)
- `mp_pa_mpjpe` — Multi-person PA-MPJPE (simultaneous alignment)
- `inter_dist` — Inter-person root distance error
