# Feature Fusion Alternatives for the Encoder

Current approach: three separate MLPs project keypoints (xy or xyz), camera (CLIFF), and image features to 512-D each, then sum them element-wise.

```
query_token = kps_token + cliff_token   # (P, L, C, 512)
context     = img_token                 # (P, L, C, 512)
```

The alternatives below replace the `query_token = kps_token + cliff_token` line (and optionally also how context is combined). All assume `embedding_dim = D = 512`.

---

## E1 — Concatenate then Project (Early Fusion)

Project all modalities to a lower bottleneck dim, concatenate, then project back up.

```python
# __init__
self.kps_proj   = Mlp(in_features=17*3, out_features=128)
self.cliff_proj = Mlp(in_features=3,    out_features=128)
self.img_proj   = nn.Sequential(nn.LayerNorm(1024), Mlp(in_features=1024, out_features=128))
self.fusion     = Mlp(in_features=128*3, out_features=512)

# forward
kps_low   = self.kps_proj(keypoints.reshape(P, L, C, -1))   # (P,L,C,128)
cliff_low = self.cliff_proj(cliffcam)                        # (P,L,C,128)
img_low   = self.img_proj(imgfeat)                           # (P,L,C,128)
query_token = self.fusion(torch.cat([kps_low, cliff_low, img_low], dim=-1))  # (P,L,C,512)
context = torch.zeros_like(query_token)  # or remove context path
```

**When to use:** Simplest way to allow cross-modal interaction before projection. More parameters than summation but fully differentiable. Good first ablation.

**Limitation:** Treats all three modalities symmetrically; no learned importance weighting.

---

## E2 — FiLM (Feature-wise Linear Modulation)

Use the CLIFF camera token to *modulate* the keypoint token via an affine transform. Camera parameters act as a conditioning signal that reshapes the keypoint feature space.

```python
# __init__
self.kps_encoder   = Mlp(in_features=17*3, out_features=512)
self.film_proj     = Mlp(in_features=3,    out_features=512*2)   # predicts gamma + beta
self.img_encoder   = nn.Sequential(nn.LayerNorm(1024), Mlp(1024, 512))

# forward
kps_token          = self.kps_encoder(keypoints.reshape(P, L, C, -1))
gamma, beta        = self.film_proj(cliffcam).chunk(2, dim=-1)   # each (P,L,C,512)
query_token        = gamma * kps_token + beta
context            = self.img_encoder(imgfeat)
```

**When to use:** Camera parameters are a strong conditioning signal (they define the view geometry). FiLM is well-established in conditional generation and multi-modal settings. Expressly models "how does this camera view change the meaning of these keypoints?"

**Limitation:** Asymmetric — CLIFF modulates keypoints but not the other way around. May underfit if cliff features are weak.

---

## E3 — Mixture-of-Experts (MoE) Soft Routing

Learn a per-token gating vector over the three modalities so the network can dynamically weight them.

```python
# __init__
self.kps_encoder   = Mlp(in_features=17*3, out_features=512)
self.cliff_encoder = Mlp(in_features=3,    out_features=512)
self.img_encoder   = nn.Sequential(nn.LayerNorm(1024), Mlp(1024, 512))
self.gate_proj     = nn.Linear(512*2, 3)   # routes over 3 modalities

# forward
kps_token   = self.kps_encoder(keypoints.reshape(P, L, C, -1))   # (P,L,C,512)
cliff_token = self.cliff_encoder(cliffcam)                        # (P,L,C,512)
img_token   = self.img_encoder(imgfeat)                           # (P,L,C,512)

gates = torch.softmax(self.gate_proj(torch.cat([kps_token, cliff_token], dim=-1)), dim=-1)
# gates: (P,L,C,3)
src   = torch.stack([kps_token, cliff_token, img_token], dim=-1)  # (P,L,C,512,3)
query_token = (src * gates.unsqueeze(-2)).sum(-1)                  # (P,L,C,512)
context = torch.zeros_like(query_token)
```

**When to use:** When the relative importance of image features vs. geometric cues is expected to vary across views or persons (e.g., occluded views should up-weight geometry, visible views should up-weight image features).

**Limitation:** Gate is computed from kps+cliff only (not image), to avoid the chicken-and-egg of gating the signal you are computing. Can be extended.

---

## E4 — Cross-Attention Fusion (Perceiver-style)

Treat the three modality tokens as a short sequence and use cross-attention to fuse them into a single output token.

```python
# __init__
self.kps_encoder   = Mlp(in_features=17*3, out_features=512)
self.cliff_encoder = Mlp(in_features=3,    out_features=512)
self.img_encoder   = nn.Sequential(nn.LayerNorm(1024), Mlp(1024, 512))
self.fusion_attn   = nn.MultiheadAttention(512, num_heads=8, batch_first=True)

# forward
kps_token   = self.kps_encoder(keypoints.reshape(P, L, C, -1))
cliff_token = self.cliff_encoder(cliffcam)
img_token   = self.img_encoder(imgfeat)

# Stack modalities as a length-3 sequence
src = torch.stack([kps_token, cliff_token, img_token], dim=-2)  # (P,L,C,3,512)
flat_src = src.reshape(P*L*C, 3, 512)
# Query with the keypoint token (primary modality)
q = kps_token.reshape(P*L*C, 1, 512)
fused, _ = self.fusion_attn(q, flat_src, flat_src)              # (P*L*C, 1, 512)
query_token = fused.reshape(P, L, C, 512)
context = torch.zeros_like(query_token)
```

**When to use:** When you want learned attention weights over modalities per token, including self-weighting. Most expressive of the options here.

**Limitation:** Adds a full attention layer to the encoder. More memory and compute than E1–E3.

---

## Summary

| Option | Params added | Interaction | Best for |
|--------|-------------|-------------|----------|
| E1 Concat+Project | ~3× bottleneck MLPs + fusion MLP | Explicit cross-modal in MLP | First ablation, simple |
| E2 FiLM | 1 extra MLP (2D output) | Camera conditions keypoints | Camera-dependent features |
| E3 MoE gating | 1 small linear (gate) | Soft per-token routing | Variable view reliability |
| E4 Cross-attn | 1 MHA layer | Full pairwise attention | Maximum expressiveness |

Recommended order to try: E2 → E1 → E3 → E4.
