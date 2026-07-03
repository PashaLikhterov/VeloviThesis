# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Install (development mode):**
```bash
pip install -e ".[dev]"
# Additional runtime deps for the benchmarking pipeline:
pip install scvelo wandb umap-learn
```

**Conda environment (GPU cluster):**
```bash
conda env create -f environment.yml
conda activate velovi
```

**Run tests:**
```bash
pytest tests/                          # full suite
pytest tests/external/velovi/         # veloVI-specific tests
pytest tests/path/to/test_file.py::test_name  # single test
```

**Lint / format:**
```bash
ruff check src/                        # lint
ruff format src/                       # format
ruff check --fix src/                  # auto-fix lint issues
```

**Run the benchmarking pipeline locally:**
```bash
python -m scvi.experimental.velovi_improvements.runner \
  /path/to/data_dir \
  --datasets pancreas_endocrinogenesis \
  --output-dir results/velovi_benchmark \
  --plot-results --use-wandb \
  --wandb-project RNA-Velocity
```

**Re-plot streamlines from a W&B artifact:**
```bash
python -m scvi.experimental.velovi_improvements.replot \
  --wandb-run ENTITY/PROJECT/RUN_ID \
  --dataset dentate_gyrus \
  --output-dir replot_outputs/RUN_ID
```

**Run TIVelo standalone:**
```bash
python -m scvi.experimental.velovi_improvements.run_tivelo \
  /path/to/adata.h5ad --output-dir tivelo_out \
  --cluster-edge Stem:Progenitor
```

**Cluster scripts** (Run:AI / SLURM wrappers in `scripts/`):
- `scripts/run_benchmark_transformer.sh` — full benchmark suite
- `scripts/run_tivelo.sh` / `scripts/run_tivelo_gazit.sh` — TIVelo guidance runs
- `scripts/run_adata_combined.sh` — adata_combined experiments
- Scripts accept env vars `DATA_DIR`, `DATASETS`, `OUTPUT_DIR`, `WANDB_PROJECT`, `USE_TIVELO_GUIDANCE`, `TIVELO_PRIOR_STRENGTH`, etc.

---

## Architecture

### Core scvi-tools (upstream)

Standard scvi-tools layout: models live in `src/scvi/external/<model>/` with `_model.py` (high-level API inheriting `BaseModelClass`), `_module.py` (PyTorch `nn.Module` / Pyro model), and an `__init__.py` re-exporting public symbols. Training is wired through PyTorch Lightning via `scvi.train.TrainRunner`. Data is managed with `AnnDataManager` + `DataSplitter`.

### veloVI (`src/scvi/external/velovi/`)

The baseline RNA-velocity VAE. Key files:
- `_model.py` — `VELOVI`: trains a VAE on spliced/unspliced counts and exposes `get_velocity()`, `get_latent_representation()`.
- `_module.py` — `VELOVAE`: PyTorch module with kinetic rate decoder (alpha, beta, gamma, switching time).
- `_gnn_model.py` / `_gnn_module.py` — `VELOVIWithGNN`: extends VELOVI with a `NeighborMessageAggregator` that runs message passing over a cell kNN graph before encoding. Configurable with attention, gating, residual, and difference modes.
- `_transformer_model.py` / `_transformer_module.py` — `VELOVITransformerEncoder`: replaces the MLP encoder with a neighborhood-aware transformer.
- `_embedding_graph.py` — `LatentEmbeddingGraphBuilder`: builds a row-stochastic similarity graph from latent embeddings (cosine or RBF). `smooth_velocities_with_graph` left-multiplies velocities by this matrix for post-hoc latent smoothing.
- `_graph_utils.py` — helpers to attach expression/latent kNN graphs to `adata.obsp`.

### Benchmarking pipeline (`src/scvi/experimental/velovi_improvements/`)

A self-contained harness that trains all variants under a single preprocessing scaffold and evaluates them with shared neighbor graphs and embeddings. Entry point: `runner.py`.

**Data flow:**
1. `datasets.py` — loads `.h5ad` (with filename aliasing and layer harmonisation), applies `PreprocessConfig` (wraps scVelo preprocessing), builds UMAP/PCA embedding.
2. `runner.py:VELOVIImprovementRunner._run_single()` — trains variants in order: scVelo dynamics → baseline VELOVI → latent smoothing → GNN → transformer refiner → TIVelo guidance. Each stage is wrapped defensively; failures are recorded in `tables/*_stage_status.csv`.
3. `training.py` — helpers consumed by the runner: W&B session management, stream-embedding computation (PCA or UMAP), graph construction, cell-type label inference, alignment-vector preparation.
4. `transformer_velocity.py` — standalone transformer refiner (`TransformerConfig`, `refine_velocities_with_transformer`). Takes latent coords + neighbor indices + baseline velocity and learns a residual correction with configurable loss weights (alignment, smoothness, supervision, cell-type, boundary).
5. `metrics.py` — computes velocity norm, local smoothness, and cosine alignment in two evaluation contexts (expression kNN and latent kNN).
6. `benchmark.py` — richer benchmark suite: CBDir, TransCosine, velocity coherence, FUCCI accuracy.
7. `analysis.py` — streamline plots (fixed per-context 2D canvas) and graph diagnostics (PAGA + force-directed layout).
8. `plot_bundle.py` — saves a W&B artifact (`adata.h5ad` + `velocities.npz` + `metadata.json`) for reproducible re-plotting.
9. `replot.py` — downloads a plot-bundle artifact from W&B and regenerates streamlines without re-running training.

**Config:**
- `config.py:TrainingConfig` — single dataclass controlling all hyperparameters, flags, and W&B settings. All CLI flags map 1-to-1 to fields here.
- `dataset_configs/*.yaml` — per-dataset spec (layer keys, cell-type key, cluster edges, preprocessing toggle, scvelo loader name).

**Evaluation design (important):**
- Expression context: one fixed kNN graph built from gene expression, shared by all variants.
- Latent context: one fixed kNN graph built from the *baseline* latent representation (`--latent-metric-n-neighbors`, default 15). Alignment vectors are always computed in gene space even when latent neighbors are used, so metrics remain dimensionally consistent across contexts.

### TIVelo (`src/scvi/experimental/tivelo/`)

Separate RNA-velocity method that optimizes per-cell velocities to align with a topology-aware directed neighbor tree. Integrated into the pipeline as an optional guidance prior: `runner.py` runs TIVelo, attaches `adata.layers["tivelo_velocity"]`, and can pass it as supervised targets to the transformer refiner or use it to compute additional benchmark metrics.

### Model variant naming convention

| Key | Description |
|-----|-------------|
| `baseline` | Plain VELOVI |
| `baseline_latent` | VELOVI + post-hoc latent smoothing |
| `baseline_gnn` | VELOVI with GNN encoder |
| `baseline_gnn_latent` | GNN + latent smoothing |
| `baseline_transformer` | VELOVI + transformer residual refiner |
| `baseline_transformer_latent` | Transformer + latent smoothing |
| `scvelo_dynamic` | scVelo dynamical model baseline |

---

## Key dependencies

- `scvelo` — preprocessing and scVelo dynamical baseline
- `wandb` — experiment logging and plot-bundle artifact storage
- `lightning` — training loop (via scvi-tools base classes)
- `pyro-ppl` — probabilistic generative model
- `scanpy` — single-cell analysis utilities and PAGA
- `umap-learn`, `pynndescent` — UMAP embedding

Python ≥ 3.11 required. GPU recommended; pass `--cpu-only` to force CPU.
