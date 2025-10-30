# MV-HMR Codebase Understanding

**Generated:** 2025-10-23
**Purpose:** Comprehensive documentation of the MV-HMR codebase for quick reference in future sessions.

---

## 1. PROJECT OVERVIEW

**Project Name:** MV-HMR (Multi-View Human Mesh Recovery)

**Purpose:** State-of-the-art deep learning system for recovering 3D human body mesh parameters (SMPL/SMPL-X format) from multi-camera video sequences. The system predicts full-body pose, shape, and translation parameters for multiple interacting people in multi-camera environments.

**Primary Dataset:** CHI3D - A multi-person, multi-camera dataset containing synchronized video captures from 4 cameras of people interacting.

**Key Features:**
- Handles multiple people in a single sequence
- Multi-camera perspective fusion using temporal and spatial attention mechanisms
- Predicts both camera-space and world-space body parameters
- Advanced loss functions combining multiple supervision signals
- Checkpoint management with early stopping and resumable training

---

## 2. MAIN ENTRY POINTS

### train.py (352 lines)
Main training script using Hydra for configuration management:
- Initializes all components (model, optimizer, scheduler, dataloaders, losses)
- Implements training loop with validation every N epochs
- Supports distributed training via HuggingFace Accelerator
- Features:
  - Mixed precision training (FP16)
  - Gradient accumulation and clipping
  - Weights & Biases integration for experiment tracking
  - Early stopping based on validation loss
  - Checkpoint saving (best, periodic, interrupted)
  - Resume from checkpoint functionality

### evaluate.py (227 lines)
Evaluation script for running inference on datasets:
- Loads trained checkpoints
- Predicts SMPL parameters for each sequence
- Saves predictions in standardized PyTorch format (body_pose, betas, global_orient, transl)
- Handles multi-person and multi-camera data

---

## 3. MODEL ARCHITECTURE

### Main Model: MultiGVHMR
**Location:** `src/models/stam.py` (345 lines)

**Architecture Flow:**
```
Input (2D Keypoints)
    ↓
Learned Position Embedder (2D → 32D)
    ↓
Condition Embedders:
  ├─ CLIFF Camera Embedder (3D → 512D)
  └─ Image Sequence Features Embedder (1024D → 512D)
    ↓
Temporal Attention (RoPE-based, 12 layers default)
    ↓
Spatial Attention (Graph-based, optional)
    ↓
Output Heads:
  ├─ Pose Head (→ 126D body pose + 6D global orientation)
  ├─ Betas Head (→ 10D shape parameters)
  └─ Pred Cam Head (→ 3D camera parameters)
```

### Model Components

**1. Temporal Attention Layers** (`src/models/encoder.py`):
- Uses Rotary Position Embeddings (RoPE) for positional encoding
- Multi-head self-attention with masking support
- Processes temporal sequences with optional attention masks for long sequences
- 12 transformer encoder layers (configurable)

**2. Spatial Attention Layers** (`src/models/spatial_attn.py`, 241 lines):
- Graph-based attention for cross-camera relationships
- PyTorch Geometric MessagePassing architecture
- Supports multi-head attention with learnable query/key/value projections
- Can be enabled/disabled via configuration

**3. RoPE (Rotary Position Embeddings)** (`src/models/rope.py`):
- Implements rotary position embeddings for better positional encoding
- Supports sequences up to 4096 tokens

**4. Attention Types:**
- Sequential: Temporal → Spatial (residual connection)
- Parallel: Temporal and Spatial in parallel with residual sum

**5. Aggregation Modules** (`src/models/aggregate.py`):
- **MeanAggregation:** Averages features across time and camera dimensions
- **BetasBiLSTMAggregation:** Uses bidirectional LSTM to aggregate shape parameters
- **PoseBiLSTMAggregation:** Similar for pose parameters

### Configuration Parameters
From `train.yaml`:
- latent_dim: 512 (hidden dimension)
- temporal_layers: 12
- spatial_layers: 0 (currently disabled)
- attention_type: "sequential"
- spatial_dim_factor: 4.0
- dropout: 0.1
- max_len: 120 (maximum sequence length with windowing)

---

## 4. LOSS FUNCTIONS

**Location:** `src/loss.py` (332 lines)

### Loss Components

**1. SimpleLoss**:
- MSE loss on normalized pose and betas
- Weight: 1.0

**2. InCamLoss** (Camera-space supervision):
- cr_j3d: Root-aligned 3D joint positions (weight: 500)
- transl_c: Camera translation (weight: 1)
- j2d: 2D joint reprojection (weight: 1000)
- cr_verts: Root-aligned 3D vertices (weight: 500)
- verts2d: 2D vertex reprojection (weight: 1000)

**3. WorldLoss** (World-space supervision, newly added):
- verts_w: Predicted vertices in world space (weight: 50)
- joints_w: Predicted joints in world space (weight: 50)
- global_orient_w: Global orientation in world space (weight: 2.0)
- Transforms camera-space predictions to world using extrinsics

**4. InterDistanceLoss** (Multi-person consistency):
- Enforces consistent inter-person distances between predictions and ground truth
- Operates at sequence level using graph pointers
- Weight: 1.0

**5. GlobalLoss** (optional):
- transl_w: World translation rollout loss
- static_conf_bce: Static joint binary cross-entropy

---

## 5. DATASET

### CHI3D Dataset
**Location:** `src/datasets/chi3d.py` (150+ lines)

**Structure:**
- Root directory: `/mnt/gpid08/users/jorge.pueyo/chi3d/`
- Split: train (all but last 100) / val or test (last 100 sequences)
- 4 synchronized cameras per sequence: "50591643", "58860488", "60457274", "65906101"
- Preprocessed GT in: `chi3d/preprocessed_gt/*.pt`
- Image features in: `chi3d/imgfeat/*.pt`
- Video frames in: `chi3d/train/subject/videos/camera/action.mp4`

**Data Format:**
- Per sequence: (P, L, C) where P=people, L=frames, C=cameras
- Includes:
  - SMPL parameters (world and camera space)
  - Camera intrinsics and extrinsics (4 cameras)
  - 3D keypoints and vertices
  - 2D projections
  - Bounding boxes
  - Image features (1024D from visual encoder)
  - Frame masks for validity

**Preprocessing:**
- Clips sequences to max_len=100 for training/validation
- Full length for testing
- Expands pose/betas across cameras
- Computes 2D projections and bounding boxes

---

## 6. TRAINING PIPELINE

### Trainer Class
**Location:** `src/trainer.py` (361 lines)

**Training Loop:**

1. **Batch Preparation** (`_prepare_batch`):
   - Creates augmented noisy 2D observations from GT 3D keypoints
   - Applies WHAM augmentation
   - Random hand/leg modifications
   - Visibility masking
   - Normalization to [-1, 1] range

2. **Forward Pass**:
   - Model ingests: 2D observations, CLIFF camera features, image features
   - Returns: predicted pose, betas, camera parameters

3. **Loss Computation** (`_compute_loss`):
   - Combines: simple + incam + inter_dist + world losses
   - Each loss independently weighted

4. **Optimization**:
   - AdamW with ScheduleFree (lr: 8e-4)
   - Gradient clipping (max 3.0)
   - MultiStepLR scheduler (milestones: [200, 350], gamma: 0.5)
   - Gradient accumulation (1 step)

5. **Validation**:
   - Runs every 10 epochs
   - Computes metrics: PA-MPJPE, MPJPE, PVE, inter-distance, acceleration
   - Early stopping with patience=3

6. **Checkpointing**:
   - Saves best checkpoint (minimum validation loss)
   - Periodic checkpoints every 10 epochs
   - Training state (epoch, best_val_loss, early_stopping_counter)

---

## 7. METRICS AND EVALUATION

### SMPLMetric
**Location:** `src/metrics.py` (100+ lines)

**Computed Metrics:**
- **PA-MPJPE**: Procrustes-aligned mean per-joint position error (mm)
- **MPJPE**: Mean per-joint position error (mm)
- **PVE**: Per-vertex error (mm)
- **MP-PA-MPJPE**: Multi-person procrustes-aligned error
- **Inter-distance**: Inter-person distance consistency
- **Acceleration**: Joint acceleration error

All metrics aggregate across people, frames, and cameras with proper masking.

---

## 8. CONFIGURATION SYSTEM (Hydra)

**Config Files:**
- `src/configs/train.yaml`: Training configuration
- `src/configs/eval.yaml`: Evaluation configuration

**Key Training Configurations:**

```yaml
train:
  batch_size: 28
  num_epochs: 1000
  grad_acc_steps: 1
  optimizer: {lr: 8e-4, betas: [0.95, 0.999], warmup_steps: 100}
  grad_clip: 3.0
  num_workers: 6
  checkpoint_freq: 10
  seed: 42
  resume_from: null

model:
  latent_dim: 512
  temporal_layers: 12
  spatial_layers: 0
  attention_type: "sequential"
  dropout: 0.1
  max_len: 120

weights:
  cr_j3d: 500.0
  transl_c: 1.0
  cr_verts: 500.0
  j2d: 1000.0
  verts2d: 1000.0
  transl_w: 1.0
  iprd: 1.0  # inter-person distance
  verts_w: 50.0
  joints_w: 50.0
  global_orient_w: 2.0  # recently increased
```

---

## 9. UTILITY MODULES

### Key Utilities

**Normalization** (`src/utils/normalize.py`, 109 lines):
- Normalizes SMPL parameters using BEDLAM statistics
- Converts between rotation representations (axis-angle ↔ 6D rotation ↔ matrix)
- Supports denormalization for inference

**Keypoint Processing** (`src/utils/keypoints.py`):
- 2D-3D projection utilities
- Visibility masking
- Bounding box computation

**Data Augmentation** (`src/utils/augment.py`, 265 lines):
- WHAM-style 3D keypoint noise augmentation
- Random hand/leg occlusion
- Visibility mask generation

**Geometric Utilities** (`src/utils/geo.py`, 496 lines):
- Camera-to-world transformations
- Local translation velocity rollout
- Camera angular velocity computation
- Coordinate system conversions

**SMPL-X Body Model** (`src/utils/smplx_lite.py`, 410 lines):
- Lightweight SMPL-X implementation
- Forward kinematics (vertices and joints from parameters)
- Supports 10 shape parameters, 21 body joints (COCO-17 mapping)
- 437 vertices for full body

**Matrix Operations** (`src/utils/matrix.py`, 1719 lines):
- Comprehensive rotation and transformation matrices
- Quaternion operations
- Procrustes alignment

**Rendering** (`src/utils/render.py`, 205 lines):
- Mesh rendering for visualization
- Multi-person rendering support

---

## 10. DIRECTORY STRUCTURE

```
mv-hmr/
├── train.py                      # Main training script
├── evaluate.py                   # Evaluation script
├── train.sh / eval.sh            # SLURM job submission scripts
├── src/
│   ├── configs/
│   │   ├── train.yaml           # Training config
│   │   └── eval.yaml            # Evaluation config
│   ├── datasets/
│   │   └── chi3d.py             # CHI3D dataset loader
│   ├── loss.py                  # All loss functions
│   ├── metrics.py               # Evaluation metrics
│   ├── trainer.py               # Training loop
│   ├── models/
│   │   ├── stam.py              # Main MultiGVHMR model
│   │   ├── encoder.py           # RoPE attention blocks
│   │   ├── spatial_attn.py      # Graph-based attention
│   │   ├── aggregate.py         # Aggregation modules
│   │   ├── rope.py              # Rotary position embeddings
│   │   ├── prope.py             # Camera-aware PRoPE (new)
│   │   └── temporal_attn.py     # Temporal attention (new)
│   └── utils/
│       ├── normalize.py         # Parameter normalization
│       ├── keypoints.py         # Keypoint utilities
│       ├── augment.py           # Data augmentation
│       ├── geo.py               # Geometric transformations
│       ├── smplx_lite.py        # SMPL-X body model
│       ├── matrix.py            # Matrix operations
│       ├── project.py           # Projection utilities
│       ├── bbx.py               # Bounding box utilities
│       ├── render.py            # Mesh rendering
│       └── [other utilities]
├── notebooks/
│   ├── chi3d.ipynb              # CHI3D dataset exploration
│   ├── imgfeat_extract.ipynb    # Image feature extraction
│   ├── rerun_preds.ipynb        # Re-run predictions
│   └── [other notebooks]
├── body_models/                 # SMPL-X model files
├── outputs/                     # Training outputs and checkpoints
└── predictions/                 # Evaluation predictions
```

---

## 11. RECENT DEVELOPMENT

### Git History
- Commit 542c424: "feat: add new WorldLoss" - Latest feature
- Commit 7e1b282: "Initial commit" - Project initialization

### Recently Modified Files
- `train.py`: Enhanced checkpoint and resumption logic
- `trainer.py`: Improved loss computation and validation
- `loss.py`: New WorldLoss implementation
- `models/stam.py`: Model architecture refinements
- `models/aggregate.py`: Aggregation improvements
- `utils/normalize.py`: Normalization enhancements
- `configs/train.yaml`: Weight tuning (global_orient_w: 2.0)

### New Files
- `src/models/prope.py`: Camera-aware Rotary Position Embeddings (PRoPE)
- `src/models/temporal_attn.py`: Dedicated temporal attention module

---

## 12. KEY TECHNOLOGIES AND FRAMEWORKS

**Core Libraries:**
- PyTorch: Neural network framework
- PyTorch Geometric: Graph neural networks for spatial attention
- Hydra: Configuration management
- Accelerate: Distributed training abstraction
- PyTorch3D: 3D transformations and projections

**Training Infrastructure:**
- Weights & Biases: Experiment tracking
- ScheduleFree: Optimizer without learning rate scheduling
- SMPL-X: Human body model

---

## 13. NOTABLE FEATURES AND DESIGN DECISIONS

1. **Multi-Person Handling:**
   - Graph-based spatial attention for inter-person relationships
   - Inter-person distance loss ensuring consistency
   - Pointer arrays for proper batch handling

2. **Multi-Camera Fusion:**
   - CLIFF camera embeddings for weak perspective camera conditioning
   - Image sequence features (1024D visual encoder output)
   - Combines multiple camera views temporally and spatially

3. **Robust Supervision:**
   - Multiple loss terms (camera-space + world-space)
   - Weak perspective camera model
   - Joint and vertex supervision in both 2D and 3D
   - Root-relative alignment for scale invariance

4. **Normalization Strategy:**
   - Uses BEDLAM statistics for parameter normalization
   - 6D rotation representation for stability
   - Handles both axis-angle and matrix representations

5. **Advanced Architectures:**
   - Rotary Position Embeddings (RoPE) for temporal sequences
   - Graph neural networks for spatial relationships
   - Optional bidirectional LSTM aggregation for shape parameters

6. **Training Stability:**
   - Gradient clipping (max 3.0)
   - Mixed precision training (FP16)
   - Dropout (0.1) for regularization
   - Early stopping with patience

7. **Reproducibility:**
   - Fixed random seed (42)
   - Configuration-driven training
   - Checkpoint management for resumption

---

## 14. EXECUTION WORKFLOWS

### Training
```bash
# Local training
python train.py

# SLURM job submission
sbatch train.sh

# With custom config
python train.py experiment.name=my_exp train.num_epochs=500
```

### Evaluation
```bash
# Basic evaluation
python evaluate.py eval.checkpoint=outputs/best_experiment/checkpoints/best

# With custom settings
python evaluate.py eval.checkpoint=path eval.split=test eval.batch_size=1
```

### Resuming Training
```bash
python train.py train.resume_from=outputs/exp/checkpoints/best
```

---

## 15. UNIQUE OR NOTABLE ASPECTS

1. **World-Space Supervision (New):** Recently added WorldLoss term transforms camera-space predictions to world coordinates using extrinsics, enabling global orientation and world-space joint/vertex supervision.

2. **Camera-Aware Embeddings:** Uses CLIFF camera parameters (weak perspective) as conditioning, encoding camera-specific geometric information.

3. **Sequence-Level Aggregation:** Shape parameters (betas) are aggregated across entire sequences via mean or LSTM, treating them as person-invariant.

4. **Flexible Attention Mechanism:** Can switch between sequential and parallel attention arrangement, with windowing support for very long sequences (up to 120 frames).

5. **Graph-Based Multi-Person Modeling:** Spatial attention constructs graphs of people, enabling direct inter-person message passing.

6. **Comprehensive Metrics:** Computes both single-person (PA-MPJPE, MPJPE, PVE) and multi-person metrics (inter-distance, acceleration).

7. **Active Development:** Recent additions suggest ongoing research into camera encoding (PRoPE) and temporal attention variants.

---

## Quick Reference: Key File Paths

- **Main Entry:** [train.py](train.py), [evaluate.py](evaluate.py)
- **Model:** [src/models/stam.py](src/models/stam.py)
- **Losses:** [src/loss.py](src/loss.py)
- **Training Loop:** [src/trainer.py](src/trainer.py)
- **Dataset:** [src/datasets/chi3d.py](src/datasets/chi3d.py)
- **Config:** [src/configs/train.yaml](src/configs/train.yaml)
- **Metrics:** [src/metrics.py](src/metrics.py)
- **SMPL Model:** [src/utils/smplx_lite.py](src/utils/smplx_lite.py)
- **Normalization:** [src/utils/normalize.py](src/utils/normalize.py)

---

**Last Updated:** 2025-10-23
**Repository:** MV-HMR (Multi-View Human Mesh Recovery)
