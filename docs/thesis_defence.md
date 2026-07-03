# Thesis Defence — veloVI Improvements

## Motivation Story — Why Each Improvement Was Built

---

### Chapter 1 · The Problem with Baseline veloVI

veloVI is a per-cell model. For each cell it sees `[Ms_i; Mu_i]` — one smoothed expression vector — and independently encodes it into a latent position `z_i`. From `z_i` it infers where the cell sits on its kinetic trajectory (ρ, τ, π) and reads off the velocity as the ODE derivative at that point.

**What is lacking:** The encoder ignores every other cell. Two neighbouring cells that are biologically at the same stage of differentiation may still land at different `z` positions because their local expression neighbourhoods are slightly different, or because the encoder is sensitive to whatever noise remains after moment smoothing. This produces a velocity field where adjacent cells in the manifold point in inconsistent directions — the field is locally incoherent, making streamline plots noisy and biological transitions hard to read.

**Goal of all three improvements:** make the velocity field locally coherent — cells at the same biological stage should agree on direction — without discarding the principled kinetic model that veloVI provides.

---

### Chapter 2 · First Attempt — T Matrix (Latent Smoothing)

**What was lacking in veloVI that this targets:** The velocity field is noisy because each cell's velocity is computed from its own `z_i` in isolation. However, the latent space `z` produced by veloVI is not random — it is regularised by the KL term toward `N(0,I)`, so cells at similar biological states cluster together in `z`. This structure already exists. We are just not using it.

**Goal:** Reduce local velocity noise by leveraging the structure that already exists in `z` — without any retraining.

**Solution:** After training, build a row-stochastic transition matrix `T` from pairwise cosine similarity in latent space. Then smooth: `v_smooth = T · v`. Each cell's velocity becomes a weighted average of its latent neighbours' velocities. Cells that the encoder already decided are similar get blended together.

**Why this was expected to help:** If two cells are close in `z`, their kinetic trajectories should be similar. Averaging their velocities reduces noise while preserving direction — the weighted average of many vectors pointing roughly the same way still points that way, but with less jitter.

**What it does not fix:** T matrix is entirely post-hoc. It does not change `z`, does not change how the encoder works, and does not change the kinetic rates. The smoothing is blind to the actual expression dynamics — it treats all latent neighbours equally regardless of whether they are biologically upstream or downstream. At branching points, averaging over neighbours from two different lineages actively produces a wrong result. More fundamentally, it does not teach the model anything — the same noisy `z` that produced the noisy velocities is used to smooth them, so the improvement is bounded by how much structure was already in `z`.

---

### Chapter 3 · Second Attempt — GNN Encoder

**What was lacking that T matrix could not fix:** T matrix smoothed the output but not the representation. The root cause of incoherence is the encoder — it maps each cell's expression to `z` without seeing its neighbours, so `z_i` does not encode local context. A better `z` — one that captures not just cell `i` but also what its neighbourhood looks like — would lead to better ρ, τ, π, and therefore better velocities, without any post-hoc correction.

**Goal:** Inject neighbourhood information directly into the encoding step so that `z_i` reflects local biological context, not just the individual cell's expression.

**Solution:** Before the MLP encoder, run a message passing step. For each cell `i`, fetch the expression vectors `[Ms_j; Mu_j]` of its k=15 nearest neighbours from a stored expression kNN graph. Project them, aggregate (weighted average, optionally attention-weighted), and concatenate the aggregated message onto cell `i`'s own features:

```
enriched_i = [Ms_i; Mu_i; aggregated_message_i]  ∈ ℝ^{2G+H}
```

This enriched vector is what the MLP encoder receives. Everything downstream — `z_i`, ρ, τ, π, velocity — now has neighbourhood context baked in. The ELBO objective is unchanged.

**Why this was expected to help over T matrix:** The GNN encodes neighbourhood context during training, not after. The encoder learns to use neighbour information to produce a more biologically coherent `z`. Better `z` → better state assignment π → better inferred kinetic times ρ, τ → better velocity. The correction happens at the source, not downstream. Unlike T matrix, the GNN can learn which neighbours are informative and down-weight irrelevant ones via attention.

**What it does not fix:** The GNN improves `z` and therefore the generative model, but the velocity is still the ODE derivative — a function of the global kinetic rates (α, β, γ) and the inferred times. The training objective is still ELBO, which is about reconstructing Ms and Mu, not about producing directionally correct velocities. There is no explicit pressure during training to align velocities with the direction cells are actually moving in the embedding. The model can produce a coherent latent space and still have a velocity field that is misaligned with the observed transcriptional dynamics if the kinetic model assumptions do not fit well.

---

### Chapter 4 · Third Attempt — Transformer Velocity Refiner

**What was lacking that the GNN could not fix:** Both T matrix and GNN improve the upstream representation. But neither explicitly optimises for velocity direction. The ELBO only rewards models that reconstruct Ms and Mu well under the kinetic model — a perfect reconstruction score is compatible with a velocity field that points in the wrong direction relative to the manifold. What we really want is velocities that are coherent with where cells are actually going, as revealed by their local expression change.

**Goal:** Directly correct the velocity field using an objective that is explicitly about velocity direction — align velocities with observed local expression changes, enforce smoothness across neighbours, and optionally anchor to a topology-aware prior (TIVelo).

**Solution:** After baseline training, freeze veloVI and train a small separate transformer network as a residual corrector. For each cell `i`, it forms a sequence of tokens from `z_i` and its neighbours' latent coordinates, runs multi-head self-attention, and predicts a correction `Δv_i`:

```
v_refined = v_baseline + Δv_i
```

The residual design guarantees that if the transformer learns nothing, the output is the baseline. Training uses a multi-term loss that is explicitly about velocity quality:

- **Alignment loss:** `1 − cos(v_refined, Ms_{N(i)[0]} − Ms_i)` — the refined velocity should point toward where the cell's nearest neighbour is in expression space
- **Smoothness loss:** `‖v_refined_i − v_baseline_j‖²` for neighbours `j` — adjacent cells should agree
- **Supervised loss (optional):** `‖v_refined − v_tivelo‖²` — optionally pull toward TIVelo's topology-consistent velocities

**Why this was expected to help over GNN:** The transformer is the only model in the pipeline that is trained with a loss that directly penalises velocity direction errors. The GNN produces a better `z` but cannot know that the resulting velocities will point the wrong way — the ELBO does not see velocity direction. The transformer sees the final velocity field and explicitly corrects it. The attention mechanism allows it to learn, per-cell, which neighbours' context is relevant for the correction, including cells at lineage boundaries where T matrix smoothing would have averaged the wrong direction.

**Why residual:** If the transformer is wrong, adding a small `Δv ≈ 0` leaves the baseline intact. This makes the architecture conservative — improvements only happen when the network is confident, and the baseline is never destroyed.

---

### Summary of the arc

| Step | Root problem addressed | Mechanism | What it cannot fix |
|---|---|---|---|
| Baseline veloVI | — | per-cell VAE, kinetic ODE | noisy velocity field, no neighbourhood context |
| T matrix | velocity field noise | post-hoc averaging in latent space | does not improve z; wrong at branch points; no training signal |
| GNN encoder | encoder ignores neighbours | message passing before encoding | no explicit velocity direction objective; ELBO ≠ velocity quality |
| Transformer refiner | velocity direction misalignment | residual correction with direction-aware loss | depends on quality of baseline z; small network, limited capacity |

---

## Slide Script

---

### Slide 1 · Title

**"Improving RNA Velocity Estimation: Latent Smoothing, GNN Encoder, and Transformer Refinement on veloVI"**

---

### Slide 2 · Baseline — veloVI

**What it does:** Fits a probabilistic model of RNA splicing kinetics using a VAE.

- Input: moment-smoothed spliced `Ms_i ∈ ℝ^G` and unspliced `Mu_i ∈ ℝ^G` per cell (computed by `scv.pp.moments`, k=30 kNN average of raw counts)
- Encoder (MLP): `[Ms_i; Mu_i] → z_i` (latent, 10-D), each cell encoded **independently**
- Decoder: `z → (π, ρ, τ)` — state assignment, induction/repression time fractions; rates α, β, γ, t_s are global learned parameters
- Velocity: `v_i = β·u_ind(ρ_i·t_s) − γ·s_ind(ρ_i·t_s)` — ds/dt from the kinetic ODE at the cell's inferred time, **not** a direct function of Ms/Mu
- Training: ELBO = reconstruction likelihood − KL(q(z) ∥ p(z))

**Limitation being addressed:** The MLP encoder treats each cell in isolation; it ignores neighbourhood structure in the manifold.

---

### Slide 3 · Improvement 1 — Latent Smoothing (`baseline_latent`)

**Idea:** After training, average velocities across cells that are similar in the latent space.

**Steps:**
1. Extract latent embeddings `Z ∈ ℝ^{N×d}` from trained encoder
2. Build transition matrix `T`:
   - Compute pairwise cosine similarity: `sim(z_i, z_j) = (z_i · z_j) / (‖z_i‖ ‖z_j‖)`, mapped to [0,1]
   - Zero out diagonal (no self-loops)
   - Sparsify: keep only entries above the 99th percentile
   - Row-normalise → `T` is row-stochastic
3. Smooth: `v_smooth = T · v`

**No retraining required.** Implemented in `scvi/external/velovi/_embedding_graph.py`.

---

### Slide 4 · Improvement 2 — GNN Encoder (`baseline_gnn`)

**Idea:** Inject neighbourhood information *during encoding* via message passing on a cell kNN graph.

**Architecture addition — `NeighborMessageAggregator`:**
1. Pre-compute a k=15 expression kNN graph (once, before training)
2. For each cell `i` in a mini-batch, fetch neighbour indices `N(i)`
3. Project neighbour features: `h_j = ReLU(Linear([Ms_j; Mu_j]))` for j ∈ N(i)
4. Optional: attention weights, difference vectors `Ms_j − Ms_i`, gating with learnable scalar
5. Aggregate: `m_i = mean(h_j)` (or attention-weighted)
6. Gate-mix: `ẑ_i = σ(gate) · m_i + encoder_input_i`
7. Feed `ẑ_i` into the standard MLP encoder → `z_i` → kinetic decoder

The rest of the VELOVI generative model and ELBO are **unchanged**. Implemented in `_gnn_module.py:NeighborMessageAggregator`.

---

### Slide 5 · Improvement 3 — Transformer Velocity Refiner (`baseline_transformer`)

**Idea:** Train a small separate network to apply a *residual correction* to baseline velocities, with attention over local neighbourhoods.

**Inputs (after baseline training):**
- Latent coordinates `Z` and 2-D embedding coords
- Baseline velocities `v_baseline` from trained veloVI
- Neighbour indices (expression kNN, k=15)
- Alignment vectors `Δx_i = Ms_{N(i)[0]} − Ms_i` (smoothed spliced delta to nearest neighbour)
- Optional: TIVelo supervision target `v_tivelo`

**Network — `TransformerSequenceEncoder`:**
1. For cell `i`, form a sequence of tokens: `[i, N(i)[0], …, N(i)[k-1]]`
2. Each token: latent features + direction vector `x_j − x_i` + token-type embedding (anchor vs. neighbour)
3. Add sinusoidal positional encoding; pass through `n_layers` transformer encoder blocks (multi-head self-attention + feed-forward)
4. Extract anchor-cell output → predict residual `Δv_i`
5. Output: `v_refined = v_baseline + Δv_i`

**Loss:**
```
L = w_align  · ‖P · v_refined − Δx‖²      # velocities should explain local expression change
  + w_smooth · Σ_{j∈N(i)} ‖v_i − v_j‖²   # neighbouring cells should agree
  + w_dir    · direction_loss              # optional angular penalty
  + w_sup    · ‖v_refined − v_tivelo‖²    # optional TIVelo supervision
```
`P` is a projection matrix (PCA components, 8-D by default) mapping gene-space velocities into the stream-embedding space.

Implemented in `velovi_improvements/transformer_velocity.py`.

---

### Slide 6 · Evaluation Framework

**Two fixed evaluation contexts** (same graph reused for all variants — prevents confounding):

| Context | Neighbour graph | Alignment vectors |
|---|---|---|
| Expression | kNN on gene expression (k=30) | `spliced[N(i)[0]] − spliced[i]` |
| Latent | kNN on baseline `z` (k=15) | same gene-space formula |

**Primary metrics (both contexts):**

| Metric | Formula | Interpretation |
|---|---|---|
| Cosine alignment | `mean_i cos(v_i, Δx_i)` | Do velocities point where cells are going? |
| Local smoothness | `mean_i mean_{j∈N(i)} ‖v_i − v_j‖` | Are neighbouring velocities consistent? (lower = smoother) |
| Velocity norm | `mean_i ‖v_i‖` | Magnitude sanity check |

**Benchmark metrics (expression context only):**

- **CBDir** (cross-boundary direction): `cos(v_i, x_j − x_i)` for cells `i` in source cluster, `j` in target cluster at known biological transitions — measures whether velocities point across the correct lineage boundary
- **VeloCoH**: for cell `i`, weight its neighbours by `exp(cos(Δx_j, v_i) / 2σ²)`, predict a target expression as the weighted sum, then score `cos(predicted − x_i, v_i)` — measures whether the velocity is coherent with the transcriptional trajectory
- **FUCCI sign accuracy**: for ordered cell-cycle positions, fraction of genes where `sign(v_next − v_current) == sign(s_next − s_current)`

---

### Slide 7 · Summary

| Variant | Locality enters where | Extra training | Reuses baseline weights |
|---|---|---|---|
| `baseline` | — | full VAE | — |
| `baseline_latent` | post-hoc graph averaging | none | yes |
| `baseline_gnn` | encoder input (message passing) | full VAE (new architecture) | no |
| `baseline_transformer` | post-hoc residual refiner | small refiner (~10 epochs) | yes |

---

## Architecture Details — Precise Block-by-Block

Notation: N = cells, G = genes (~2000 HVGs), d = 10 (latent dim), H = hidden dim, k = neighbours.

---

### Architecture 1 — Baseline veloVI

#### Block 1 · Encoder (MLP)
| | |
|---|---|
| **Input** | `[Ms_i ; Mu_i] ∈ ℝ^{2G}` — moment-smoothed spliced and unspliced counts concatenated per cell |
| **Network** | FCLayers (ReLU, BatchNorm) → two heads: `mean_encoder`, `var_encoder` |
| **Output** | `μ_z ∈ ℝ^d`, `σ²_z ∈ ℝ^d` (Softplus activation); sample `z ~ N(μ_z, σ²_z) ∈ ℝ^d` |

Each cell is encoded **independently** — no neighbourhood information used.

#### Block 2 · Global kinetic rates (learnable parameters, not from decoder)
| | |
|---|---|
| **Parameters** | `α ∈ ℝ^G` (transcription), `β ∈ ℝ^G` (splicing), `γ ∈ ℝ^G` (degradation), `t_s ∈ ℝ^G` (switch time) |
| **Constraint** | All passed through `Softplus` to ensure positivity; shared across all cells |

#### Block 3 · Decoder
| | |
|---|---|
| **Input** | `z ∈ ℝ^d` |
| **Output** | `π_α ∈ ℝ^{G×4}` (Dirichlet concentration for state assignment), `ρ ∈ (0,1)^G` (induction time fraction), `τ ∈ (0,1)^G` (repression time fraction) |
| **State assignment** | `π ~ Dirichlet(π_α)` — 4 states per gene per cell: induction, induction-steady, repression, repression-steady |

#### Block 4 · Kinetic ODE solutions (closed form, no network)
Cell-specific times: `t_ind = ρ · t_s`, `t_rep = τ · (t_max − t_s)` where `t_max = 20`.

Induction ODEs (`du/dt = α − β·u`, `ds/dt = β·u − γ·s`), closed-form solution at `t_ind`:
```
u_ind(t) = (α/β)(1 − e^{−βt})
s_ind(t) = (α/γ)(1 − e^{−γt}) + α/(γ−β) · (e^{−γt} − e^{−βt})
```
Repression starts from `(u_0, s_0)` at the switch point `t_s`, ODEs (`du/dt = −β·u`, `ds/dt = β·u − γ·s`).

**Output of this block:** four `(û, ŝ)` pairs — one per kinetic state — each `∈ ℝ^G`.

#### Block 5 · Likelihood (mixture of Gaussians over 4 states)
```
p(Ms_i | z_i) = Σ_{k=0}^{3} π_{i,k} · N(Ms_i ; ŝ_k, σ²_s)
p(Mu_i | z_i) = Σ_{k=0}^{3} π_{i,k} · N(Mu_i ; û_k, σ²_u)
```
`σ²` per state and gene are learned (`scale_unconstr`, Softplus).

#### Block 6 · ELBO training objective
```
L = E[log p(Ms,Mu|z)] − KL(q(z|Ms,Mu) ∥ N(0,I)) − KL(Dirichlet(π_α) ∥ Dirichlet(0.25·1))
  − penalty_scale · (1 − kl_weight) · end_penalty
```
`end_penalty` enforces continuity: `‖u_0 − u_switch‖² + ‖s_0 − s_switch‖²` where `u_switch, s_switch` are the observed values at the switch point.

#### Block 7 · Velocity extraction (inference only)
```
v_i = π_{i,0} · (β·u_ind − γ·s_ind)   # induction state ds/dt
    + π_{i,2} · (β·u_rep − γ·s_rep)   # repression state ds/dt
    + π_{i,1} · 0                      # induction-steady: v ≈ 0
    + π_{i,3} · 0                      # repression-steady: v ≈ 0
```
**Final output:** `v ∈ ℝ^{N×G}` — expected velocity as a weighted sum over states.

---

### Architecture 2 — Baseline + Latent Smoothing

Runs entirely **after** baseline training. The generative model is not changed.

#### Block 1 · Input
| | |
|---|---|
| **Input** | `Z ∈ ℝ^{N×d}` from baseline encoder (mean `μ_z`), `V ∈ ℝ^{N×G}` from baseline velocity |

#### Block 2 · Similarity matrix
```
Z_norm = Z / (‖Z‖_row + ε)               # ℝ^{N×d}, L2-normalise rows
S = Z_norm · Z_norm^T                    # ℝ^{N×N}, pairwise cosine in [-1, 1]
S = (S + 1) / 2                          # map to [0, 1]
S[i,i] = 0                               # remove self-loops
```
Sparsify: set `S[i,j] = 0` if `S[i,j] < percentile(S, 99)`.

#### Block 3 · Row-normalise → transition matrix
```
T[i,j] = S[i,j] / Σ_j S[i,j]           # ℝ^{N×N}, row-stochastic, sparse
```

#### Block 4 · Smooth
```
V_smooth = T · V                         # ℝ^{N×G}
```
| | |
|---|---|
| **Input** | `V ∈ ℝ^{N×G}` (baseline), `T ∈ ℝ^{N×N}` (row-stochastic, sparse) |
| **Output** | `V_smooth ∈ ℝ^{N×G}` — each cell's velocity is a weighted average of all cells' velocities, weighted by latent similarity |

---

### Architecture 3 — Baseline + GNN Encoder (`VELOVIWithGNN`)

Replaces the standard MLP encoder with a `GraphAugmentedEncoder = NeighborMessageAggregator + MLP`.  
The decoder, kinetic model, and ELBO are **identical to baseline**.

#### Block 1 · Pre-training: build expression kNN graph
| | |
|---|---|
| **Input** | `Ms ∈ ℝ^{N×G}`, `Mu ∈ ℝ^{N×G}` — full smoothed dataset stored as buffers (once) |
| **Output** | `neighbor_index ∈ ℤ^{N×k}` (k=15), `neighbor_weight ∈ ℝ^{N×k}` stored in `adata.obsp` |

#### Block 2 · NeighborMessageAggregator — per mini-batch cell `i`
**Step 1 — Fetch neighbours (no gradient through this)**
```
Input:  encoder_input = [Ms_i; Mu_i] ∈ ℝ^{2G}
        neighbor_index[i] ∈ ℤ^k  →  {Ms_j, Mu_j} for j ∈ N(i)
f_j   = [Ms_j ; Mu_j] ∈ ℝ^{2G},  stacked → ℝ^{k×2G}
```

**Step 2 — Project neighbours**
```
h_j = projection(f_j)   # Linear(2G → H) + ReLU + Dropout + Linear(H → H) + ReLU,  H = gnn_hidden_dim (128)
    → ℝ^{k×H}
```

**Step 3 — Attention (optional)**
```
a_j = Tanh(Linear(2G → H)) · Linear(H → 1)   # attention score per neighbour → ℝ^k
w_j = softmax(a_j) * neighbour_weight[j]      # element-wise with kNN weight
w_j = w_j / Σ w_j                             # renormalise
```
Without attention: `w_j = 1/k` (uniform).

**Step 4 — Aggregate**
```
aggregated = Σ_j w_j · h_j    ∈ ℝ^H
projected  = aggregated        # after optional difference and residual terms (below)
```

**Optional difference stream** (when `use_differences=True`):
```
diff_j  = f_j − encoder_input          # ℝ^{k×2G}
diff_agg = Σ_j w_j · diff_j            # ℝ^{2G}
projected += difference_projection(diff_agg)   # Linear(2G → H) + ReLU
```

**Optional residual** (when `use_residual=True`):
```
projected += residual_projection(encoder_input)   # Linear(2G → H) + ReLU
```

**Optional gate** (when `use_gate=True`):
```
projected = LayerNorm(projected)
projected = σ(message_gate) * projected   # message_gate ∈ ℝ^H, learnable
```

**Step 5 — Concatenate and pass to MLP encoder**
```
enriched_input = [encoder_input ; projected]   ∈ ℝ^{2G + H}
```
| | |
|---|---|
| **Output of aggregator** | `enriched_input ∈ ℝ^{2G + H}` (2000·2 + 128 = 4128 typically) |

#### Block 3 · MLP encoder (same structure as baseline, wider input)
```
Input:  enriched_input ∈ ℝ^{2G + H}
Output: μ_z ∈ ℝ^d,  σ²_z ∈ ℝ^d,  z ~ N(μ_z, σ²_z) ∈ ℝ^d
```

#### Block 4 · Decoder + kinetics + ELBO
Identical to baseline. The only difference from baseline is the encoder input dimension and the neighbourhood context that enters `z`.

---

### Architecture 4 — Baseline + Transformer Velocity Refiner (`baseline_transformer`)

Two-stage pipeline. **Stage 1:** train baseline veloVI (identical to Architecture 1). **Stage 2:** train the refiner below using the frozen baseline outputs.

#### Stage 2 — Pre-computation (before training loop)
| Symbol | Value | Source |
|---|---|---|
| `Z ∈ ℝ^{N×d}` | latent (d=10) | frozen baseline encoder |
| `V_base ∈ ℝ^{N×G}` | baseline velocities | frozen baseline `get_velocity()` |
| `E ∈ ℝ^{N×2}` | 2D embedding (UMAP or PCA) | `adata.obsm["X_umap"]` |
| `neighbor_index ∈ ℤ^{N×k}` | expression kNN, k=15 | shared graph |
| `Δx_i ∈ ℝ^G` | `spliced[N(i)[0]] − spliced[i]` | alignment vectors |
| `C ∈ ℝ^{P×G}` | top-P PCA components (P=8) | stream embedding |
| `v_tivelo ∈ ℝ^{N×G}` | TIVelo guidance (optional) | TIVelo run |

#### Stage 2 — Dataset: per cell `i`, build one sequence token batch
```
sequence_ids        = [i,  N(i)[0], …, N(i)[k−1]]           # ℤ^{k+1}
features            = Z[sequence_ids]                         # ℝ^{(k+1)×d}   (latent coords)
sequence_velocity   = V_base[sequence_ids]                    # ℝ^{(k+1)×G}
direction_j         = E[j] − E[i]  for j ∈ N(i);  dir[0]=0  # ℝ^{(k+1)×2}
token_type          = [0, 1, 1, …, 1]                        # anchor=0, neighbour=1
```

#### Stage 2 — VelocityTransformer forward pass
```
x = input_proj(features)              # Linear(d → H),    ℝ^{(k+1)×H},  H=128
  + velocity_proj(sequence_velocity)  # Linear(G → H)
  + direction_proj(sequence_direction)# Linear(2 → H)
  + token_type_emb(token_type)        # Embedding(2, H)
  + pos_embedding[:k+1]               # learnable ℝ^{(k+1)×H}, init N(0, 0.02)
→ Dropout
→ TransformerEncoder  (Pre-LN, n_layers=2, n_heads=4)   → hidden ∈ ℝ^{(k+1)×H}

anchor_hidden = LayerNorm(hidden[:, 0, :])               # ℝ^{batch×H}
delta         = output_head(anchor_hidden)               # Linear(H → G),  ℝ^{batch×G}
v_refined     = V_base[i] + delta                        # residual addition, ℝ^{batch×G}
```

#### Stage 2 — Loss computation
```
# 1. Alignment — cosine distance in gene space
pred_unit      = v_refined / ‖v_refined‖
target_unit    = Δx_i / ‖Δx_i‖                    # Δx_i ∈ ℝ^G
L_align        = mean(1 − pred_unit · target_unit)

# 2. Smoothness — MSE to baseline neighbour velocities
residual       = v_refined.unsqueeze(1) − V_base[N(i)]   # ℝ^{batch×k×G}
L_smooth       = MSE(residual, 0)

# 3. Direction — cosine distance between projected velocity and embedding directions
proj           = v_refined @ C^T                   # ℝ^{batch×P}  (gene → PCA space)
L_dir          = mean_{j∈N(i)} (1 − cos(proj, dir_j / ‖dir_j‖))

# 4. Supervised (optional TIVelo)
L_sup          = weighted_MSE(v_refined, v_tivelo)

L_total = w_align·L_align + w_smooth·L_smooth + w_dir·L_dir + w_sup·L_sup
```
Default weights: `w_align=1.0`, `w_smooth=0.1`, `w_dir=0.1`, `w_sup=0.0`.

| | |
|---|---|
| **Final output** | `v_refined ∈ ℝ^{N×G}` — residual-corrected velocity field |

---

### Key architectural differences at a glance

| | Baseline | +Latent smooth | +GNN | +Transformer refiner |
|---|---|---|---|---|
| Encoder input | `[Ms_i; Mu_i]` | same | `[Ms_i; Mu_i; m_i]` | same as baseline |
| Neighbourhood enters | — | post-hoc on V | during encoding | post-hoc on V |
| Network change | — | none (T·V) | new encoder input projection | separate network |
| Requires retraining | full VAE | none | full VAE | ~10-epoch refiner |
| Velocity space | gene (ℝ^G) | gene (ℝ^G) | gene (ℝ^G) | gene (ℝ^G) |
| Loss change vs. baseline | — | none | none (same ELBO) | new multi-term loss |

---

## Inference — How veloVI Assigns Cell States and Computes Velocity

### The problem

The true posterior `p(z, π, ρ, τ | Ms, Mu)` is **intractable**: the kinetic decoder is non-linear (exponentials in the ODE solutions), so there is no closed form for the distribution over latent variables given the smoothed counts.

---

### Approximate posterior (variational inference)

veloVI replaces the true posterior with a tractable approximate distribution:

```
q(z | Ms, Mu) = N(μ_z(Ms, Mu),  diag(σ²_z(Ms, Mu)))
```

`μ_z` and `σ²_z` are outputs of the **encoder network** — a single MLP shared across all cells (**amortized** inference). Instead of optimising a separate set of parameters per cell, one network maps any cell's smoothed counts to its posterior parameters. This scales to N >> 10⁵ cells.

`π, ρ, τ` are **not** part of the approximate posterior — they are deterministic functions of `z` via the decoder, with `π` additionally sampled from `Dirichlet(π_α(z))`.

---

### Training forward pass (one mini-batch step)

```
Step 1  Encode
        encoder_input = [Ms_i ; Mu_i]  ∈ ℝ^{2G}    # moment-smoothed counts
        μ_z, σ²_z = MLP(encoder_input)             # ℝ^d each

Step 2  Sample z  (reparameterisation trick)
        ε ~ N(0, I)
        z = μ_z + ε · √σ²_z                        # ℝ^d
        — gradient flows through μ_z, σ²_z despite the sampling —

Step 3  Global kinetic rates  (shared across all cells)
        α = Softplus(α_unconstr)   ∈ ℝ^G   # transcription rate
        β = Softplus(β_unconstr)   ∈ ℝ^G   # splicing rate
        γ = Softplus(γ_unconstr)   ∈ ℝ^G   # degradation rate
        t_s = Softplus(t_s_unconstr) ∈ ℝ^G  # switch time, clamped to [0, t_max=20]

Step 4  Decode  (cell-specific outputs)
        π_α ∈ ℝ^{G×4},  ρ ∈ (0,1)^G,  τ ∈ (0,1)^G  =  Decoder(z)
        π ~ Dirichlet(π_α)                  # soft state assignment, ℝ^{G×4}
        — rsample() makes this differentiable —

Step 5  Cell-specific kinetic times
        t_ind = ρ · t_s                    # time within induction phase
        t_rep = τ · (t_max − t_s)          # time within repression phase

Step 6  ODE solutions  (closed form, no network)
        Induction  (α > 0, du/dt = α − β·u,  ds/dt = β·u − γ·s):
          u_ind(t_ind) = (α/β)(1 − e^{−β·t_ind})
          s_ind(t_ind) = (α/γ)(1 − e^{−γ·t_ind}) + α/(γ−β)·(e^{−γ·t_ind} − e^{−β·t_ind})

        Boundary values at switch point t_s:
          u_0 = u_ind(t_s),   s_0 = s_ind(t_s)

        Repression  (α = 0, du/dt = −β·u,  ds/dt = β·u − γ·s):
          u_rep(t_rep) = u_0 · e^{−β·t_rep}
          s_rep(t_rep) = s_0 · e^{−γ·t_rep} − β·u_0/(γ−β)·(e^{−γ·t_rep} − e^{−β·t_rep})

Step 7  Mixture likelihood
        For each of the 4 states k, the predicted (û_k, ŝ_k) pair gives a Normal component.
        p(Ms_i | z_i) = Σ_{k=0}^{3} π_{i,k} · N(Ms_i ; ŝ_k, σ²_{s,k})
        p(Mu_i | z_i) = Σ_{k=0}^{3} π_{i,k} · N(Mu_i ; û_k, σ²_{u,k})
        σ² are learned per gene per state (Softplus on scale_unconstr ∈ ℝ^{2G×4}).
        Steady-state components have σ scaled by 0.1 (tighter distribution around zero).

Step 8  ELBO and backprop
        (see below)
```

---

### ELBO — exact terms from code

```
L = − E_q[ log p(s|z) + log p(u|z) ]     # reconstruction: -mixture log_prob, summed over genes
  + kl_weight · KL( N(μ_z, σ²_z) ∥ N(0,I) )    # KL for z: analytic, summed over latent dims
  + KL( Dirichlet(π_α) ∥ Dirichlet(0.25·1) )    # KL for π: analytic, summed over genes
  + penalty_scale · (1 − kl_weight) · end_penalty
```

| Term | Role |
|---|---|
| Reconstruction | Forces predicted kinetic trajectories to match observed counts |
| KL(z) | Regularises the latent space toward N(0,I); prevents posterior collapse |
| KL(π) | Concentration 0.25 encourages sparse state assignment (cells prefer one state) |
| `end_penalty` | `‖u_0 − u_switch‖² + ‖s_0 − s_switch‖²` — enforces the induction and repression ODE trajectories to be **continuous** at the switch point |
| `kl_weight` | Annealed 0→1 over `warmup_epochs` (default 100). During warmup the KL(z) is suppressed so the encoder first learns to reconstruct, then is regularised. `end_penalty` is only active during warmup (`1 − kl_weight > 0`). |

---

### Prediction pass — `get_velocity()`

After training, no gradients are computed. For each cell:

```
1. Run encoder  →  μ_z, σ²_z
   (for n_samples > 1, sample z multiple times from N(μ_z, σ²_z) and average output)

2. Run decoder  →  π, ρ, τ

3. Retrieve global rates: α, β, γ, t_s

4. Compute times:
   t_ind = ρ · t_s
   t_rep = τ · (t_max − t_s)

5. Compute ODE solutions at cell times:
   (u_ind, s_ind) at t_ind
   (u_rep, s_rep) at t_rep

6. Velocity per kinetic state (= ds/dt from the splicing ODE):
   velo_ind  = β·u_ind  − γ·s_ind
   velo_rep  = β·u_rep  − γ·s_rep
   velo_steady = 0   (both steady-state components, set to zero in code)

7. Expected velocity — weighted sum over states:
   v_i = π_{i,0}·velo_ind + π_{i,2}·velo_rep + π_{i,1}·0 + π_{i,3}·0
```

**Final output:** `v ∈ ℝ^{N×G}` — one velocity vector per cell per gene.

---

### Backpropagation, Reparameterization, and the Dirichlet

#### Why backprop cannot flow through a plain sample

The ELBO contains a term `E_{z~q}[log p(Ms,Mu|z)]`. During training we estimate this expectation by drawing one sample `z ~ q(z|Ms,Mu)`. The problem: sampling is not differentiable. The encoder outputs `μ_z, σ²_z`; we need `∂Loss/∂μ_z` and `∂Loss/∂σ²_z` to update encoder weights, but the gradient cannot pass through a stochastic node.

```
Broken graph:   Ms_i → Encoder → μ_z, σ²_z --[sample]--> z → Decoder → Loss
                                               ↑ gradient stops here
```

#### Reparameterization trick for z (Normal)

Instead of sampling `z ~ N(μ_z, σ²_z)` directly, rewrite as a **deterministic** function of a noise variable `ε` that has no parameters:

```
ε ~ N(0, I)           ← sampled once, no parameters
z = μ_z + ε · √σ²_z   ← deterministic function of (μ_z, σ²_z, ε)
```

Now the computational graph is fully differentiable:

```
Fixed graph:  Ms_i → Encoder → μ_z, σ²_z → z = μ_z + ε·√σ²_z → Decoder → Loss
                                              ↑ gradient flows here ✓
```

`∂z/∂μ_z = 1`,  `∂z/∂σ²_z = ε / (2√σ²_z)` — both computable. This is `Normal(qz_m, qz_v.sqrt()).rsample()` in PyTorch, where `rsample` means "reparameterized sample".

#### Dirichlet and its reparameterization

The decoder outputs `π_α ∈ ℝ^{G×4}` (Softplus-activated, so all positive). A Dirichlet sample `π ~ Dirichlet(π_α)` gives the soft state assignment per gene per cell.

**Why Dirichlet?** It is the natural distribution over a simplex (probabilities that sum to 1). Concentration `α_k > 1` pushes mass toward the uniform centre; `α_k < 1` pushes mass toward the corners (sparse assignment). The prior `Dirichlet(0.25·1)` has `α_k = 0.25 < 1` for all four states — it strongly encourages each gene in each cell to be assigned to **one dominant state**, not spread across all four.

**The reparameterization for Dirichlet** uses the Gamma representation:

```
X_k ~ Gamma(α_k, 1)    for k = 0,1,2,3    ← one per kinetic state
π_k = X_k / Σ_k X_k                        ← normalise → π ~ Dirichlet(α)
```

Gamma samples are reparameterized via the implicit reparameterization gradient (PyTorch's `Dirichlet.rsample()` does this internally). This lets gradients flow:

```
π_α (decoder output) → X_k = Gamma_reparam(α_k, ε_k) → π = X / ΣX → Loss
                         ↑ gradient flows back to π_α ✓
```

#### KL terms are analytic — no sampling needed

Both KL terms have closed-form solutions so they do not require sampling:

```python
# KL for z — analytic (Normal vs Normal)
KL_z = kl(Normal(μ_z, √σ²_z), Normal(0, 1)).sum(dim=1)
     = ½ Σ_d (σ²_z,d + μ²_z,d − 1 − log σ²_z,d)

# KL for π — analytic (Dirichlet vs Dirichlet)
KL_π = kl(Dirichlet(π_α), Dirichlet(0.25·1)).sum(dim=-1)
     = log Γ(Σα_k) − Σ log Γ(α_k) − log Γ(Σβ_k) + Σ log Γ(β_k)
       + Σ (α_k − β_k)(ψ(α_k) − ψ(Σα_k))     # ψ = digamma function
```

#### Why the reconstruction expectation over π requires rsample()

The reconstruction term `E_{π~Dirichlet(π_α)}[-log Σ_k π_k · N(Ms_i; ŝ_k, σ²_k)]` has **no closed form**. veloVI estimates it with one Monte Carlo sample:

```python
px_pi = Dirichlet(px_pi_alpha).rsample()   # one π* per cell per gene
reconst_loss = -MixtureSameFamily(Categorical(px_pi), dist_s).log_prob(Ms)
```

The gradient `∂Loss/∂π_α` is estimated as `∂f(π*)/∂π_α` — unbiased on average, requires `rsample()` to be differentiable.

#### How Dirichlet rsample() achieves differentiability (implicit reparameterization)

There is no simple `π = g(ε, α)` like `z = μ + ε·σ`. Instead:

**Step 1 — Gamma decomposition:**
```
X_k ~ Gamma(α_k, 1)   for k = 0,1,2,3     (one per kinetic state)
π*  = X / ΣX           ~ Dirichlet(α)
```

**Step 2 — Gamma has no explicit inverse CDF**, so the standard trick (`x = F^{-1}(u; α)`, differentiate through `F^{-1}`) doesn't work. PyTorch uses the **implicit reparameterization gradient** (Figurnov et al., 2018):

```
If x* = F_Gamma^{-1}(u; α) for fixed noise u, then:

∂x*/∂α = − (∂F_Gamma/∂α) / (∂F_Gamma/∂x)
        = − (∂F_Gamma/∂α) / p_Gamma(x*; α)
```

This requires only:
- `p_Gamma(x*; α)` — the Gamma PDF at the sample (trivially computable)
- `∂F_Gamma/∂α` — derivative of the Gamma CDF w.r.t. shape (via regularised incomplete gamma function)

No explicit `F^{-1}` needed. PyTorch implements this inside `Gamma.rsample()`, called transitively by `Dirichlet.rsample()`.

**Full gradient path for π:**
```
π_α → Gamma(α_k).rsample() [implicit reparam] → X_k → normalise → π* → likelihood → Loss
  ↑_______________________________________________________________________∂Loss/∂π_α ✓
```

#### Which parameters receive gradients from which loss terms

| Loss term | Updates |
|---|---|
| Reconstruction `-log p(Ms\|z)` | encoder (via z), decoder (via π,ρ,τ), global rates α,β,γ,t_s, scale σ² |
| `KL_z` | encoder only (μ_z, σ²_z) |
| `KL_π` | decoder only (π_α) |
| `end_penalty` | global rates α,β,γ and switch time t_s only |

The encoder is updated by reconstruction + KL_z. The decoder is updated by reconstruction + KL_π. The global kinetic rates are updated only by reconstruction + end_penalty (the KL terms do not touch them).

---

### Why each variable is global vs. cell-specific

| Variable | Scope | Reason |
|---|---|---|
| `α, β, γ` | global (per gene) | Kinetic rates are gene-level properties, not cell-level. A gene splices at the same rate regardless of which cell expresses it. |
| `t_s` | global (per gene) | The gene's switch point in pseudotime is also gene-level. |
| `z` | cell-specific (from encoder) | Captures cell state — which biological programme the cell is in, noise, batch effects. |
| `ρ, τ` | cell-specific (decoded from z) | The *fraction* of induction/repression phase the cell has progressed through varies per cell. |
| `π` | cell-specific (decoded from z) | Soft assignment — each cell can be partially in multiple kinetic states simultaneously. |
| `σ²_s, σ²_u` | per gene per state | Observation noise varies by gene and by kinetic state. |

---

## How veloVI Infers Velocity from Smoothed Counts

### What is the input?

veloVI does **not** train on raw spliced/unspliced counts. The input is:

```
Ms[i] = mean( s[j]  for j ∈ kNN(i) ∪ {i} )   ∈ ℝ^G   ← kNN-smoothed spliced
Mu[i] = mean( u[j]  for j ∈ kNN(i) ∪ {i} )   ∈ ℝ^G   ← kNN-smoothed unspliced
```

computed by `scv.pp.moments()` (k=30) **before** veloVI training. These are still cell-specific — each cell has its own neighbourhood average.

### The key distinction: velocity is not read from counts

veloVI never computes `v = β·u_obs − γ·s_obs`. Instead:

**Step 1 — Encoder maps smoothed counts to kinetic position**
```
[Ms_i ; Mu_i]  →  MLP  →  z_i ∈ ℝ^{10}
z_i  →  Decoder  →  ρ_i, τ_i, π_i
```
`ρ_i` = fraction of induction phase completed; `τ_i` = fraction of repression phase; `π_i` = soft state assignment.

**Step 2 — ODE gives the predicted trajectory point for that cell**
```
t_ind = ρ_i · t_s

u_ind(t_ind) = (α/β)(1 − e^{−β·t_ind})     ← model prediction, NOT Ms_i
s_ind(t_ind) = ...
```

**Step 3 — Velocity = derivative of ODE at that predicted point**
```
v_i = β · u_ind(t_ind) − γ · s_ind(t_ind)   ← ds/dt on the kinetic curve
```

### Why this is robust to noise

The smoothed input `Ms_i, Mu_i` is used only to infer **where** on the kinetic trajectory the cell sits (via `z_i → ρ_i, τ_i, π_i`). The velocity itself comes from the **tangent to the ODE curve** at that inferred position — not from the observed counts. Noisy counts shift the inferred position slightly, but the velocity is a smooth function of the ODE parameters (α, β, γ), not of the raw measurements.

### Comparison to scVelo

| | scVelo | veloVI |
|---|---|---|
| Velocity formula | `β·Mu_i − γ·Ms_i` (direct from counts) | `β·u_ind(t_ind) − γ·s_ind(t_ind)` (ODE at inferred time) |
| Noise sensitivity | direct — noisy counts → noisy velocity | buffered — encoder absorbs noise into z |
| kNN graph role | moment smoothing + velocity graph for plotting | moment smoothing only (graph not seen by encoder) |
| Per-cell variation | via observed counts | via inferred time ρ, τ and state π |

---

## Q & A

---

**Q: veloVI already learns cell-specific rates — what exactly is still wrong with the baseline?**

The encoder is a standard MLP that maps each cell's own `(Ms_i, Mu_i)` to `z_i` independently. Even after kNN moment smoothing, cells at the same biological state can have different smoothed values depending on their local neighbourhood. The MLP has no mechanism to further leverage neighbourhood structure during encoding — it sees one cell's smoothed counts at a time. All three improvements address this in different ways.

---

**Q: Why build the latent graph with cosine similarity rather than Euclidean distance?**

Latent representations of VAEs tend to lie on a curved manifold where angle captures direction of differentiation better than absolute distance. Cosine similarity is invariant to the scale of `z`, which matters because encoder variance is not uniform across the latent space. It also directly maps to [0,1] after the `(sim + 1) / 2` shift, making row-normalisation straightforward.

---

**Q: Latent smoothing is a linear operation — couldn't you just train the model with a graph regularisation term instead?**

Yes, that is effectively what the GNN encoder does for `z`, and what `w_smooth` does in the transformer loss for `v`. Latent smoothing is purely post-hoc and requires no changes to the generative model. It is useful as an ablation: if it helps, the latent space already encodes useful neighbourhood structure; if the GNN helps more, the structured encoding itself matters.

---

**Q: The GNN graph is built on expression counts — isn't that circular, since veloVI is also trained on expression?**

The graph is used to aggregate *neighbour context* into the encoder input, not to define the likelihood or the latent space directly. veloVI's decoder still has to reconstruct the spliced/unspliced counts for each cell from `z` under the kinetic model. The graph acts as a denoising prior on the encoder input, analogous to the neighbours used in scVelo's moment estimation. The ELBO objective remains the same.

---

**Q: How is the GNN graph stored and accessed during mini-batch training?**

The full `N × k` neighbour index matrix and weight matrix are stored in `adata.obsp` before training begins (`add_graph_to_adata`). At each forward pass, `NeighborMessageAggregator` holds the full spliced/unspliced count matrices as registered buffers and indexes into them with the neighbour indices from the batch. This means all neighbour features are available without a separate graph-mini-batching scheme.

---

**Q: Why residual in the transformer refiner? Why not just predict the final velocity directly?**

Without a residual, the refiner must reconstruct the full velocity field from scratch — a harder optimization starting from random weights. With `v_refined = v_baseline + Δv`, the refiner only needs to learn the correction; if `Δv → 0` the output is the baseline. This guarantees the model cannot perform worse than the baseline at initialisation and prevents the refiner from discarding valid kinetic information already in `v_baseline`.

---

**Q: The alignment loss uses `P · v_refined` — what is `P` and why project into a lower-dimensional space?**

`P` is the first 8 PCA components of the expression data, used to project gene-space velocities into a lower-dimensional "stream embedding" space. This is the same projection used to generate scVelo streamline plots. The rationale: gene-space velocities are very high-dimensional (~2000 genes) and noisy. The alignment target `Δx_i = Ms_{N(i)[0]} − Ms_i` is also high-dimensional. Computing the alignment loss in the PCA space focuses the gradient on the directions of major expression variation and reduces noise.

---

**Q: `Δx_i = Ms_{N(i)[0]} − Ms_i` uses only the single nearest neighbour — why not average over all neighbours?**

Using only the first neighbour gives a directional target: the vector from cell `i` to its single closest neighbour in smoothed expression space is a local, unambiguous direction of transcriptional change. Averaging over all k neighbours would produce a smoother but potentially ambiguous target (especially near branch points where neighbours come from different lineages).

---

**Q: CBDir is computed at cluster boundaries — how are those boundaries defined?**

By default the pipeline collects all cross-cluster neighbour pairs from the expression kNN graph (any edge `(i,j)` where `cluster[i] ≠ cluster[j]`). When a dataset YAML defines explicit `cluster_edges` (e.g., `Stem → Progenitor`), the metric is restricted to those directed pairs, which provides a biologically-motivated and more interpretable score. The choice does not affect relative rankings between variants since the same boundaries are used for all.

---

**Q: Is the evaluation graph the same one used to train the GNN encoder?**

No. The GNN training graph is built at k=15 to aggregate local context during encoding. The evaluation graph for the expression context uses k=30 (the same k used for scVelo moment estimation and UMAP), and the latent context graph is built from baseline latent embeddings at k=15 after training. The evaluation graphs are fixed before any model is trained and used identically for all variants. This is the key design choice that makes the metric comparisons valid.

---

**Q: Why two evaluation contexts (expression and latent)?**

A single context can produce misleading results if a model happens to fit that particular graph topology well. Expression-context metrics can favour models that memorise the expression kNN structure; latent-context metrics reward models with a coherent latent manifold. A genuine improvement should score better in both. If a variant improves only in latent space, it may be overfitting the latent geometry without improving the actual velocity field.

---

**Q: The transformer is trained after veloVI — isn't total compute budget unfairly higher for that variant?**

The refiner is deliberately small (default: 2 layers, 128-D hidden, 4 heads, 10 epochs, batch 128). In wall-clock terms it is a small fraction of the full veloVI training. The comparison is architecturally motivated: the question is whether, *given the same trained baseline*, a lightweight post-hoc module can improve the velocity field. It is not a compute-matched comparison, and is not claimed to be.

---

**Q: What happens at branching points? Can the transformer handle cells whose neighbours come from different lineages?**

In principle yes — the transformer's self-attention can weight tokens differently per cell. At a branch point, neighbours from different downstream fates will produce conflicting direction vectors in the sequence; the attention mechanism can learn to down-weight ambiguous neighbour tokens. However, this is not explicitly enforced. The `w_smooth` loss could hurt at branch points by penalising velocity divergence that is biologically real; setting it to zero for such datasets is a valid ablation.

---

**Q: How does TIVelo supervision interact with the transformer? Could it just replace the alignment loss?**

TIVelo provides a velocity vector per cell derived by optimising alignment with a directed neighbour tree built from clustering. When `w_sup > 0`, the refiner is pulled toward this target. The alignment loss and TIVelo supervision are complementary: alignment uses local expression deltas (data-driven, gene-space), while TIVelo uses a topology-aware directed graph (prior-driven, structure-space). Using both avoids the case where the transformer fits TIVelo's tree perfectly but ignores the actual kinetics.

---

**Q: Why does scVelo dynamics not emit a gene likelihood score in your tables?**

scVelo dynamics is not a VAE and does not define a joint probabilistic model of `(s, u)` with a tractable likelihood. It fits per-gene kinetic ODEs by method of moments, minimising reconstruction error in a non-probabilistic framework. The gene-likelihood column in the results table is `NaN` for scVelo by design.

---

**Q: How reproducible are the results across runs?**

The preprocessing, kNN graphs, and embedding are fixed before training and saved. Model training uses PyTorch Lightning with a fixed random seed (if set). Checkpointing is enabled by default, so a run can be resumed without retraining. W&B plot-bundle artifacts (`adata.h5ad` + `velocities.npz` + `metadata.json`) allow exact reproduction of all figures from any previous run without any model code.
