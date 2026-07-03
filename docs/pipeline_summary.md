# VELOVI Improvements Pipeline – Implementation Summary

This document captures the exact implementation choices in this repository so the work can be contrasted with prior literature.

## Data Ingestion & Preprocessing

* **Robust dataset loader** (`src/scvi/experimental/velovi_improvements/datasets.py:1-440`):
  * Resolves multiple filename aliases, harmonizes `Ms`/`Mu` layers, enforces float32 shapes, and assigns `adata.X = Ms`.
  * Optional preprocessing: `PreprocessConfig.apply()` wraps `scv.pp.filter_and_normalize`, PCA/neighbor construction, and moments with graceful fallbacks. The runner can skip this stage with `--skip-preprocess`.
  * SciPy compatibility shim resurrects `sparse_matrix.A/A1`, letting legacy scVelo/TIVelo code run on ≥1.14.

## Baseline VELOVI (Generative Model)

* Training orchestrated in `VELOVIImprovementRunner._run_single()` (`runner.py:268-306`):
  * Handles checkpointing, warm-up/finetune epochs, and uses Lightning accelerators (`accelerator="gpu"` by default).
  * Produces raw velocities + latent embeddings (`latent = model.get_latent_representation()`).

## Latent Smoothing

* Builder `LatentEmbeddingGraphBuilder` (`scvi/external/velovi/_embedding_graph.py:24`) creates a row-stochastic similarity matrix from the latent space.
* Applied to baseline, transformer, and GNN outputs when enabled (`runner.py:456-684`), yielding variants like `baseline_latent`, `transformer_latent`, etc.

## VELOVIWithGNN (Graph Neural Encoder)

* Expression / latent graphs are attached via `add_stream_graph` (`training.py:262`) using concatenated spliced/unspliced counts.
* `VELOVIWithGNN` is instantiated with switches for attention, gating, residual, and difference messages (`runner.py:746-780`).
* Latent smoothing can be stacked on top of GNN outputs (`runner.py:818-844`).

## Transformer Velocity Refiner

* Configuration lives in `TransformerConfig` (`transformer_velocity.py:15`), including attention size, loss weights, supervision toggles, and device.
* `refine_velocities_with_transformer` (`runner.py:645-684`) consumes latent coordinates, local sequences, and optional TIVelo supervision to learn a residual correction.

## TIVelo Guidance

* Standalone CLI (`run_tivelo.py:70-210`) can run the entire TIVelo pipeline on any `.h5ad`, including custom `--cluster-edge SRC:DEST` constraints.
* In-runner integration (`runner.py:407-432`):
  * Invokes `tivelo(...)`, captures the resulting velocity layer, logs TIVelo-specific metrics, and stores the guidance vector for supervision/blending.
  * Guidance can be blended into metrics/plots and logged to wandb.

## Evaluation & Diagnostics

* **Metric contexts** (`runner.py:333-347`):
  * Expression context uses a fixed expression-based kNN graph per dataset.
  * Latent context builds one kNN graph from the baseline latent (`--latent-metric-n-neighbors`), but reuses gene-space alignment vectors so metrics remain comparable.
* **Uniform metrics** (`metrics.py:9-65` + `runner.py:362-391`):
  * For every variant, we log gene-likelihood (if defined), mean velocity norm, local smoothness, and cosine alignment in *both* contexts. scVelo dynamics does not emit a gene likelihood, so its entry remains NaN by design.
* **Benchmark suite** (`benchmark.py:52-220`):
  * Computes CBDir, TransCosine, velocities coherence, FUCCI accuracy, etc., for each velocity field (baseline, scVelo, transformer, TIVelo, …).
* **Plots**:
  * Streamline figures reuse a single embedding per context and apply the same color palette as the original AnnData (`analysis.py:17-205`). Titles follow “{Space} – {Method}”.
  * Additional diagnostics (PAGA + force-directed layout) are generated per run using Scanpy/scVelo (`analysis.py:207-264`) and stored under `velovi_<dataset>/diagnostics/`.

## CLI & Scripts

* Rich CLI (`runner.py:955-1310`) exposes every toggle: GNN, transformer, TIVelo guidance, latent metric k, `--skip-preprocess`, `--cpu-only`, etc.
* Job scripts:
  * `scripts/run_pancreas_transformer.sh` – Runs the full transformer stack with TIVelo guidance, skipping redundant preprocessing.
  * `scripts/run_pancreas_latent30.sh` – Same as above but sets latent metric k=30 for parity with scVelo preprocessing.
  * `scripts/run_tivelo_dynamic.sh` – Runs only TIVelo + scVelo dynamical baselines for comparison studies.

## Logging & Reproducibility

* Progress logs annotate every major step (dataset loading, scVelo dynamics, TIVelo, transformer, latent smoothing, plotting).
* Warnings are suppressed globally to keep stdout readable; informative `print` statements show pipeline status.
* All diagnostic tables (per-method metrics, runtime) are persisted under `results/velovi_<dataset>/tables/`.

This stack provides a single harness that can be used to benchmark VELOVI, latent smoothing, GNNs, transformer refiners, and TIVelo guidance on equal footing—matching contexts/metrics so results can be compared directly to other RNA-velocity studies.

