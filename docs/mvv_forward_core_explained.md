# `_forward_core` in SS2D_MVV — Conceptual Explanation

This document explains what happens inside `SS2D_MVV._forward_core` in
[src/models/decoders/mvv.py](../src/models/decoders/mvv.py).

The method takes a tensor of shape `(P, d_inner, L, C)` — people, feature
dimension, frames, cameras — and returns `(P, L, C, d_inner)` after running
a selective state-space model (SSM) over it.

There are three conceptual phases: **CrossScan**, **Selective Scan**, and **CrossMerge**.

---

## The Setup: Why Scan at All?

The input is a 2D grid of tokens — one token per `(frame, camera)` cell, for
each person. A standard transformer would attend over all `L × C` positions
jointly, but that is O((LC)²). A state-space model (Mamba/S4) is O(LC) — it
processes tokens as a sequence and maintains a running hidden state instead of
attending back to every past token.

The catch: SSMs are inherently **1D** (they process a sequence). Our data is
**2D** (frames × cameras). The CrossScan/CrossMerge pair is the mechanism that
bridges this gap: it serialises the 2D grid into multiple 1D sequences, runs an
independent SSM along each sequence, then sums the results back onto the grid.

---

## Phase 1 — CrossScan: Flattening the (L, C) Grid into 4 Sequences

```
Input:  (P, D, L, C)
Output: (P, 4, D, L*C)   — 4 independent orderings of the same tokens
```

The grid has `L` rows (frames) and `C` columns (cameras). Reading it in
different orders gives the SSM different "neighbours" for each token. Four
orderings are used:

### Pattern 0 — View-sweep (row-major)
```
f0c0 → f0c1 → f0c2 → ... → f1c0 → f1c1 → ...
```
Read left-to-right, top-to-bottom. For any token `(l, c)`, its left-context
is all cameras of the same frame that came before it, and all previous frames.
This is the natural ordering if you think "first finish one frame, then move to
the next".

### Pattern 1 — Temporal-sweep (column-major)
```
c0f0 → c0f1 → c0f2 → ... → c1f0 → c1f1 → ...
```
Read top-to-bottom, left-to-right (transpose then flatten). For any token
`(l, c)`, its left-context is the full temporal history of camera `c`, then
all previous cameras. This is the natural ordering if you think "follow one
camera through time, then move to the next camera".

### Pattern 2 — Zigzag temporal
```
c0: f0 → f1 → f2 → ... (forward in time)
c1: fL → fL-1 → ... → f0 (backward in time)
c2: f0 → f1 → ... (forward again)
...
```
Even-indexed cameras are scanned forward in time; odd-indexed cameras are
scanned backward. This creates a "snaking" path through the grid and ensures
that the transition between adjacent cameras sees context from both directions
of time. It is particularly useful for detecting cross-view correspondences at
frame boundaries.

### Pattern 3 — Reverse view-sweep
The reverse of pattern 0. Every token that was at position `i` in pattern 0
is now at position `L*C - 1 - i`. This gives each token right-context (future
frames/cameras) in addition to left-context from pattern 0.

**Why 4 patterns?** A 1D SSM can only look *backwards* along the sequence it
is given. By running four SSMs with four different orderings, every token
accumulates context from all four "directions" of the 2D grid: across cameras,
across time, and diagonally (zigzag). Each pattern contributes a different
inductive bias about which neighbourhood matters.

---

## Phase 2 — Selective Scan: Running the SSM on Each Sequence

```python
x_dbl = torch.einsum("p k d l, k c d -> p k c l", xs, self.x_proj_weight)
dts, Bs, Cs = torch.split(x_dbl, [R, N, N], dim=2)
dts = torch.einsum("p k r l, k d r -> p k d l", dts, self.dt_projs_weight)
```

For each of the 4 sequences the model projects each token into three
content-dependent quantities:

| Variable | Shape | Role |
|----------|-------|------|
| `dts` (Δ) | `(P, K, d_inner, S)` | Step size — how far to advance time for this token |
| `Bs` | `(P, K, d_state, S)` | Input gate — how much of this token to write into the hidden state |
| `Cs` | `(P, K, d_state, S)` | Output gate — how much of the hidden state to read out |

All three are *input-dependent* — computed fresh from each token rather than
being fixed parameters. This is the "selective" part of selective SSM (Mamba):
the model learns *when* to remember (large Δ, large B) and *when* to forget
(small Δ, small B) based on the content of each token.

The hidden state `h` is updated at each sequence position `i` as:

```
h[i] = exp(Δ[i] * A) * h[i-1]  +  B[i] * x[i]
y[i] = C[i] * h[i]
```

- `A` is a fixed (learned but not input-dependent) decay matrix — it controls
  how fast past states are forgotten.
- The exponential `exp(Δ * A)` means a large Δ causes rapid forgetting of
  history; a small Δ preserves it.
- `B[i] * x[i]` is how much the current token writes into memory.
- `C[i] * h[i]` is how much memory is read out to form the output.

**Confidence modulation (Option D)** hooks into this mechanism by scaling `Bs`
by the per-position mean keypoint confidence before the scan:

```python
Bs = Bs * conf_flat   # conf_flat: (P, 1, 1, S)
```

A camera-frame with low confidence (many occluded keypoints) gets a smaller B
— it writes less into the hidden state. The recurrent dynamics still propagate
information *through* that position (the state `h` keeps evolving), but the
unreliable observation influences the state less than a high-confidence one.

### The batched call

```python
xs_flat  = xs.view(P, K*d_inner, S)   # merge K and D for one batched kernel call
dts_flat = dts.view(P, K*d_inner, S)
As       = -exp(A_logs)                # (K*d_inner, d_state)
```

`_selective_scan` calls the Mamba CUDA kernel once for all `K * d_inner`
channels simultaneously. The output `ys` has shape `(P, K*d_inner, S)`,
which is reshaped back to `(P, K, d_inner, L, C)`.

---

## Phase 3 — CrossMerge: Combining the 4 Outputs

```
Input:  (P, K=4, d_inner, L, C)   — one output grid per scan pattern
Output: (P, d_inner, L*C)         — summed back into a single flat grid
```

Each of the 4 SSM outputs is first un-permuted back to row-major order
(reversing the flattening step from CrossScan) and then **summed**:

```
y = y_pattern0 + y_pattern1 + y_pattern2 + y_pattern3
```

The sum means every output token is the result of four different recurrences
— one that "saw" it as part of a frame-sweep, one as part of a camera-sweep,
one as part of a zigzag, and one in reverse. Each contributes a different
view of what the neighbourhood looks like.

Finally the result is reshaped to `(P, L, C, d_inner)` and layer-normalised.

---

## End-to-End Data Flow

```
(P, L, C, D)
  │
  ├─ in_proj → split into x (SSM path) and z (gate)
  │
  ├─ conv2d on x: local spatial mixing on (L, C) grid
  │
  ├─ _forward_core(x):
  │    ├─ CrossScan_MVV  → 4 sequences (P, 4, d_inner, L*C)
  │    ├─ Project per sequence → dts, Bs, Cs  (input-dependent)
  │    ├─ [conf_score scaling of Bs]
  │    ├─ selective_scan  → 4 output sequences (P, 4, d_inner, L*C)
  │    └─ CrossMerge_MVV → sum → LayerNorm → (P, L, C, d_inner)
  │
  ├─ multiply by z (SiLU gate)
  │
  └─ out_proj → (P, L, C, D)
```

The gate `z` (SiLU-activated) acts as a content-dependent amplitude modulator
on the SSM output — a common pattern in Mamba that improves expressiveness
compared to a plain linear SSM.

---

## Summary

| Step | What happens | Why |
|------|-------------|-----|
| CrossScan | Reorder the (L,C) grid 4 ways into 1D sequences | SSMs are 1D; need multiple orderings to cover all neighbourhoods |
| Project to Δ/B/C | Compute input-dependent step/gate parameters | Makes the SSM "selective" — it learns what to remember per token |
| Selective scan | Run recurrent state update along each sequence | Propagates context with O(LC) compute instead of O((LC)²) |
| Confidence scaling of B | Reduce write-strength for low-confidence positions | Prevents noisy observations from corrupting the hidden state |
| CrossMerge | Sum 4 output sequences back onto (L,C) grid | Each token aggregates context from all 4 scan directions |
