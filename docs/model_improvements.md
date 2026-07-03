# VELOVI + TIVelo Improvements: Design, Rationale, and Implementation

This note summarizes the engineering and ML decisions behind the pipeline, the concrete code we added, and why each block exists. It is written to be precise and implementation‑grounded for thesis‑level documentation.

## Overview

Goal: Improve RNA‑velocity estimation by augmenting the baseline VELOVI model with (a) latent smoothing, (b) a graph‑neural encoder, and (c) a transformer refiner that can optionally learn from a topology‑aware guidance signal (TIVelo). Evaluate all variants objectively in two contexts — expression space and model latent space — using fixed neighbor graphs and fixed plotting embeddings.

Key themes:

- Robust data ingestion/preprocessing, forward‑compatible with scVelo/SciPy changes.
- Modular training path for VELOVI, GNN, transformer; optional TIVelo guidance.
- Objective evaluation with shared metrics on fixed graphs; comparable streamlines on fixed embeddings.

---

## Data Ingestion and Preprocessing

Why: Remove brittle failure points and ensure preprocessing does not confound model comparisons.

- Robust dataset loader (alternate filenames, layer harmonization, dtype/shape checks). See `src/scvi/experimental/velovi_improvements/datasets.py:23` and `src/scvi/experimental/velovi_improvements/datasets.py:113`.
- Preprocessing wrapper guards scVelo API differences and optionally computes UMAP: `src/scvi/experimental/velovi_improvements/datasets.py:61`.
- SciPy compatibility shim re‑adds sparse `.A`/`.A1` used by scVelo: `src/scvi/experimental/velovi_improvements/datasets.py:12`.

Mathematically, preprocessing builds an expression kNN graph and moments via PCA/UMAP. We keep the preprocessing k (default 30) for denoising and manifold layout, while evaluation uses context‑specific graphs (see below).

---

## Baseline VELOVI (Generative Model)

Purpose: Fit a probabilistic model of spliced/unspliced kinetics with amortized inference, yielding a latent embedding `z` and a velocity field `v`.

- Training orchestration and checkpointing: `src/scvi/experimental/velovi_improvements/runner.py:268`.
- Latent extraction + optional latent transition graph (row‑stochastic): `src/scvi/experimental/velovi_improvements/runner.py:304` and `src/scvi/external/velovi/_embedding_graph.py:24`.

Rationale: VELOVI provides a learned representation and a generative path to velocities. The latent transition matrix `T` (cosine/RBF‑based) supports post‑hoc smoothing via `v_s = T v`.

Equation (smoothing): `v_s = T v`, where `T` is row‑stochastic (rows sum to 1).

---

## Latent Smoothing (Post‑hoc)

Purpose: Reduce local noise in the velocity field using a graph in model space.

- Builder + smoothing op: `src/scvi/external/velovi/_embedding_graph.py:24` (config) and `src/scvi/external/velovi/_embedding_graph.py:36` (build), with `smooth_velocities_with_graph` implemented at the bottom of that file.
- Used inside runner for baseline and transformer variants: `src/scvi/experimental/velovi_improvements/runner.py:685` and `src/scvi/experimental/velovi_improvements/runner.py:671`.

Rationale: The encoder’s latent space captures biological structure; left‑multiplying by a row‑stochastic transition matrix averages neighbor velocities while preserving directionality distribution.

---

## VELOVIWithGNN (Graph Neural Encoder)

Purpose: Inject locality bias into the encoder via message passing on an expression/latent kNN graph.

- Expression/latent graph construction helpers: `src/scvi/external/velovi/_graph_utils.py:27` and `src/scvi/external/velovi/_graph_utils.py:38` (add to AnnData).
- Model instantiation/training/checkpointing: `src/scvi/experimental/velovi_improvements/runner.py:746`.
- Controls for attention, gating, residual, and difference messages are passed through the constructor (same location).

Rationale: Message passing mixes neighborhood evidence during encoding rather than only post‑hoc, improving denoising and directional consistency without discarding the generative framework.

---

## Transformer Velocity Refiner (Residual Correction)

Purpose: Learn a data‑driven residual correction to baseline velocities using latent coordinates and local neighborhoods. Optionally supervise with TIVelo.

- Call site (training loop): `src/scvi/experimental/velovi_improvements/runner.py:645`.
- Inputs: latent/embedding, neighbor indices, baseline velocity, optional supervised target/weights.

Rationale: A transformer layers attention over local neighborhoods to capture higher‑order structure and correct systematic biases in the baseline field.

Objective (conceptual):

```
L = w_align * ||P v_refined − Δx||^2 + w_smooth * Σ_i Σ_j∈N(i) ||v_i − v_j||^2
    + w_sup * ||v_refined − v_guided||^2 + …
```

where `P` projects velocities into the plotting space (if used), `Δx` are local expression deltas, and `v_guided` is TIVelo supervision (optional).

---

## TIVelo Guidance (Topology‑Aware Prior)

Purpose: Provide a trajectory‑consistent velocity target by optimizing per‑cell velocities along a directed neighbor tree inferred from clustering/embedding.

- Standalone CLI: `src/scvi/experimental/velovi_improvements/run_tivelo.py:77` (core function) and `src/scvi/experimental/velovi_improvements/run_tivelo.py:160` (arg parser). Supports `--cluster-edge SRC:DEST` for known transitions.
- Runner integration: TIVelo run + guidance ingestion `src/scvi/experimental/velovi_improvements/runner.py:407`. Attaches `adata.layers["tivelo_velocity"]` and computes metrics.
- Fixed pandas→NumPy masks for sparse indexing in TIVelo metrics (SciPy compatibility): `src/scvi/experimental/tivelo/utils/metrics.py:1` (module start, updated helpers) and usage in the same file.

Rationale: Unlike VELOVI, TIVelo directly optimizes velocities to align with a directed lineage graph. It serves as an external prior/supervision source to nudge learned fields toward biologically plausible trajectories.

---

## Evaluation Methodology (Objective, Two Contexts)

Why: Improvements must be attributable to the model, not evaluation scaffolding (graphs/embeddings).

Implementation:

- Expression context: Build the expression kNN once and reuse it for all variants. Metric context creation at `src/scvi/experimental/velovi_improvements/runner.py:333`.
- Latent context: Build a latent kNN graph once from the baseline latent and reuse it; tunable via `--latent-metric-n-neighbors`. See `src/scvi/experimental/velovi_improvements/runner.py:311` and CLI at `src/scvi/experimental/velovi_improvements/runner.py:1203`.
- Metrics: one helper computes all metrics per context/variant — velocity norm, local smoothness (neighbor diffs), and cosine alignment to neighbor deltas (in gene space). See `src/scvi/experimental/velovi_improvements/metrics.py:17` and call site at `src/scvi/experimental/velovi_improvements/runner.py:362`.
  - Important detail: in latent context, we use latent neighbor indices but compute alignment vectors in gene space (dimensional consistency with velocities): `src/scvi/experimental/velovi_improvements/runner.py:320`.
- Plots: Fixed 2D canvas per context (expression stream embedding and latent stream embedding). Expression plots at `src/scvi/experimental/velovi_improvements/analysis.py:17`; latent stream embedding builder at `src/scvi/experimental/velovi_improvements/training.py:187`; latent plots invoked at `src/scvi/experimental/velovi_improvements/runner.py:950`.

Equations:

- Local smoothness: `S = mean_i mean_{j∈N(i)} || v_i − v_j ||`.
- Directional alignment: `A = mean_i cos( v_i, Δx_i )`, with `Δx_i = x_{n(i)} − x_i` for a chosen neighbor mapping.

Why this is objective:

- Fixed neighbors/embedding within a context => metrics/plots reflect velocity differences, not graph/canvas changes.
- Two contexts (expression and latent) reduce bias — gains must persist beyond one view.

---

## Scripts (Reproducible Jobs)

- Pancreas transformer + TIVelo guidance: `scripts/run_pancreas_transformer.sh:1` (uses your dataset folder; logs plots; exposes TIVelo/scVelo knobs).
- TIVelo + scVelo dynamics only: `scripts/run_tivelo_dynamic.sh:1`.
- Parity check (latent k=30): `scripts/run_pancreas_latent30.sh:1` (sets `--latent-metric-n-neighbors 30`).

---

## What Each Block Was Intended to Capture

- Latent smoothing: Benefit from the encoder’s learned manifold; reduce noise without hand tuning. (Graph‑based averaging in model space.)
- GNN encoder: Inductive bias for local structure during encoding; better denoising and directional coherence upstream.
- Transformer refiner: Learn residual corrections with attention over local neighborhoods; optionally incorporate supervision.
- TIVelo guidance: Inject topology‑aware prior from an external optimization process; align fields with directed trajectories.
- Evaluation redesign: Eliminate confounds and provide expression+latent views to validate real improvements.

---

## Notes on Design Choices

- Different k for different purposes (preprocessing k≈30 vs evaluation/GNN k≈15 by default). A job script with latent k=30 is provided to test parity.
- All new features are gated via CLI flags; defaults preserve baseline behavior when disabled.

---

## Summary

We stabilized the end‑to‑end pipeline, added three complementary model improvements (latent smoothing, GNN, transformer), integrated TIVelo as a guidance prior/supervisor, and implemented an objective evaluation regimen in two contexts with fixed scaffolds and shared metrics/plots. This yields trustworthy evidence for or against each improvement and provides reproducible, thesis‑quality artifacts.

