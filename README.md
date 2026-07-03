<a href="https://scvi-tools.org/">
  <img
    src="https://github.com/scverse/scvi-tools/blob/main/docs/_static/scvi-tools-horizontal.svg?raw=true"
    width="400"
    alt="scvi-tools"
  >
</a>

[![Stars][gh-stars-badge]][gh-stars-link]
[![PyPI][pypi-badge]][pypi-link]
[![PyPIDownloads][pepy-badge]][pepy-link]
[![CondaDownloads][conda-badge]][conda-link]
[![Docs][docs-badge]][docs-link]
[![Build][build-badge]][build-link]
[![Coverage][coverage-badge]][coverage-link]

[scvi-tools] (single-cell variational inference tools) is a package for probabilistic modeling and
analysis of single-cell omics data, built on top of [PyTorch] and [AnnData].

> **📌 This is a research fork of scvi-tools.**
> On top of the upstream package it adds RNA-velocity model extensions (veloVI + GNN/Transformer
> encoders, latent smoothing, TIVelo guidance) and a self-contained benchmarking pipeline. The
> upstream README follows below; jump to
> [**Experimental: RNA Velocity Benchmarking**](#experimental-rna-velocity-benchmarking-velovi-improvements)
> for everything this fork adds. It is **not** intended for upstream contribution.

# Analysis of single-cell omics data

scvi-tools is composed of models that perform many analysis tasks across single-cell, multi, and
spatial omics data:

- Dimensionality reduction
- Data integration
- Automated annotation
- Factor analysis
- Doublet detection
- Spatial deconvolution
- and more!

In the [user guide], we provide an overview of each model. All model implementations have a
high-level API that interacts with [Scanpy] and includes standard save/load functions, GPU
acceleration, etc.

# Rapid development of novel probabilistic models

scvi-tools contains the building blocks to develop and deploy novel probabilistic models. These
building blocks are powered by popular probabilistic and machine learning frameworks such as
[PyTorch Lightning] and [Pyro]. For an overview of how the scvi-tools package is structured, you
may refer to the [codebase overview] page.

We recommend checking out the [skeleton repository] as a starting point for developing and
deploying new models with scvi-tools.

# Basic installation

For conda,

```bash
conda install scvi-tools -c conda-forge
```

and for pip,

```bash
pip install scvi-tools
```

Please be sure to install a version of [PyTorch] that is compatible with your GPU (if applicable).

# Experimental: RNA Velocity Benchmarking (veloVI improvements)

This fork adds an RNA-velocity research project on top of the upstream `scvi-tools` package. It
extends the veloVI velocity VAE with neighborhood-aware encoders and post-hoc refinements, and
ships a self-contained pipeline that trains every variant under one preprocessing/evaluation
scaffold and logs figures + tables (optionally to Weights & Biases).

Everything the fork adds lives under two trees:

| Path | What it is |
|------|-----------|
| `src/scvi/external/velovi/` | veloVI model + the new GNN / Transformer encoders and latent-smoothing utilities |
| `src/scvi/experimental/velovi_improvements/` | benchmarking pipeline (entry point: `runner.py`) |
| `src/scvi/experimental/tivelo/` | vendored TIVelo (topology-informed velocity), used as an optional guidance prior |
| `scripts/` | thin cluster/CLI wrappers that call the runner (configured via env vars) |
| `apps/velovi_streamlit/` | Streamlit UI for launching runs |
| `notebooks/custom_dataset.ipynb` | example: register and run your own `.h5ad` |
| `docs/` | design notes (`thesis_defence.md`, `velovi_losses.txt`) |

## Model variants

The runner trains/evaluates the following variants (subject to flags/config):

| Key | Description |
|-----|-------------|
| `scvelo_dynamic` | scVelo dynamical model baseline |
| `baseline` | plain veloVI |
| `baseline_latent` | veloVI + post-hoc latent smoothing |
| `baseline_gnn` | veloVI with a GNN (message-passing) encoder |
| `baseline_gnn_latent` | GNN + latent smoothing |
| `baseline_transformer` | veloVI + transformer velocity refiner |
| `baseline_transformer_latent` | transformer + latent smoothing |

TIVelo can optionally be run alongside these and fed to the transformer refiner as a supervised
prior (`--use-tivelo-guidance`) or used to compute extra benchmark metrics.

## Install

```bash
# from the repo root
pip install -e ".[dev]"
# extra runtime deps used by the pipeline
pip install scvelo wandb umap-learn pynndescent
```

Python ≥ 3.11 and a GPU are recommended (pass `--cpu-only` to force CPU). A conda spec is provided
in `environment.yml`.

## Configuration & data

- **No secrets are committed.** Copy `.env.example` → `.env` and set `VELOVI_WORKSPACE` /
  `VELOVI_DATA_DIR` for your machine. `.env`, `*.h5ad`, `*.loom`, and `results/` are git-ignored.
- Datasets are declared as YAML in `src/scvi/experimental/velovi_improvements/dataset_configs/`
  (spliced/unspliced layer keys, cell-type key, cluster edges, preprocessing toggle, and an
  optional `scvelo_loader`). If a file is missing from your data dir but a `scvelo_loader` is set,
  the pipeline downloads it via `scvelo.datasets.<loader>()`. Bundled configs include
  `pancreas_endocrinogenesis`, `dentate_gyrus`, `gastrulation_erythroid`, `human_hspc`,
  `intestinal_organoid`, `mouse_bone_marrow`, `fucci_rpe1`, and more.

## Quickstart (local)

```bash
python -m scvi.experimental.velovi_improvements.runner \
  /path/to/data_dir \
  --datasets pancreas_endocrinogenesis \
  --output-dir results/velovi_benchmark \
  --plot-results \
  --use-wandb --wandb-project RNA-Velocity --wandb-run-group benchmark
```

Add `--skip-preprocess` if your `.h5ad` files are already preprocessed (moments computed), and
`--cpu-only` to force CPU.

## Running via wrapper scripts

`scripts/*.sh` call the same runner module and are parameterized entirely through env vars
(`WORKSPACE`, `DATA_DIR`, `OUTPUT_DIR`, `DATASETS`, `CONDA_ENV`, `WANDB_PROJECT`, …). Defaults point
at generic `$HOME`-relative paths — override them for your environment:

```bash
DATA_DIR=$HOME/scvi-tools/data \
DATASETS="dentate_gyrus" \
OUTPUT_DIR=$HOME/scvi-tools/results/velovi_benchmark \
WANDB_PROJECT=RNA-Velocity \
./scripts/run_benchmark_transformer.sh
```

Enable TIVelo guidance from a script with env toggles:

```bash
USE_TIVELO_GUIDANCE=1 TIVELO_PRIOR_STRENGTH=0.4 TIVELO_EPOCHS=100 \
./scripts/run_benchmark_transformer.sh
```

## Outputs

For each dataset `X`, `--output-dir` receives:

- `*_velocity_streamlines.png` — per-variant streamline plots
- `figures/` — comparison panels
- `tables/` — `*_advanced_summary.csv`, `*_advanced_edges.csv` (metrics),
  `*_runtime.csv` / `*_training_runtime.csv`, and `*_stage_status.csv` (per-stage success/failure).

Optional stages run defensively: if one variant fails, the run continues and records the failure in
`*_stage_status.csv`.

## Reproducible re-plotting (W&B)

With W&B enabled, each dataset logs a **plot-bundle artifact** (`adata.h5ad` + `velocities.npz` +
`metadata.json`) so streamlines can be regenerated later from a run path `ENTITY/PROJECT/RUN_ID`
without retraining:

```bash
python -m scvi.experimental.velovi_improvements.replot \
  --wandb-run ENTITY/PROJECT/RUN_ID \
  --dataset dentate_gyrus \
  --output-dir replot_outputs/RUN_ID \
  --figsize 20,12 --legend-right 0.84
```

The pipeline reuses any existing `adata.obsm["X_umap*"]` embedding rather than recomputing UMAP
(UMAP is only identifiable up to rotation/flip). To force a specific embedding, pass
`--adata-path /path/to/processed.h5ad` to `replot`. On clusters where `~/.cache/wandb` is not
writable, `replot` redirects W&B cache/config into `--output-dir` automatically.

## Standalone TIVelo

```bash
python -m scvi.experimental.velovi_improvements.run_tivelo \
  /path/to/adata.h5ad --output-dir tivelo_out --cluster-edge Stem:Progenitor
```

# Resources

- Tutorials, API reference, and installation guides are available in the [documentation].
- For discussion of usage, check out our [forum].
- Please use the [issues] to submit bug reports.
- If you'd like to contribute, check out our [contributing guide].
- If you find a model useful for your research, please consider citing the corresponding
    publication.

# Reference

If you use `scvi-tools` in your work, please cite

> **A Python library for probabilistic analysis of single-cell omics data**
>
> Adam Gayoso, Romain Lopez, Galen Xing, Pierre Boyeau, Valeh Valiollah Pour Amiri, Justin Hong,
> Katherine Wu, Michael Jayasuriya, Edouard Mehlman, Maxime Langevin, Yining Liu, Jules Samaran,
> Gabriel Misrachi, Achille Nazaret, Oscar Clivio, Chenling Xu, Tal Ashuach, Mariano Gabitto,
> Mohammad Lotfollahi, Valentine Svensson, Eduardo da Veiga Beltrame, Vitalii Kleshchevnikov,
> Carlos Talavera-López, Lior Pachter, Fabian J. Theis, Aaron Streets, Michael I. Jordan,
> Jeffrey Regier & Nir Yosef
>
> _Nature Biotechnology_ 2022 Feb 07. doi: [10.1038/s41587-021-01206-w](https://doi.org/10.1038/s41587-021-01206-w).

along with the publication describing the model used.

You can cite the scverse publication as follows:

> **The scverse project provides a computational ecosystem for single-cell omics data analysis**
>
> Isaac Virshup, Danila Bredikhin, Lukas Heumos, Giovanni Palla, Gregor Sturm, Adam Gayoso,
> Ilia Kats, Mikaela Koutrouli, Scverse Community, Bonnie Berger, Dana Pe’er, Aviv Regev,
> Sarah A. Teichmann, Francesca Finotello, F. Alexander Wolf, Nir Yosef, Oliver Stegle &
> Fabian J. Theis
>
> _Nature Biotechnology_ 2023 Apr 10. doi: [10.1038/s41587-023-01733-8](https://doi.org/10.1038/s41587-023-01733-8).

scvi-tools is part of the scverse® project ([website](https://scverse.org),
[governance](https://scverse.org/about/roles)) and is fiscally sponsored by [NumFOCUS](https://numfocus.org/).

If you like scverse® and want to support our mission, please consider making a tax-deductible
[donation](https://numfocus.org/donate-to-scverse) to help the project pay for developer time,
professional services, travel, workshops, and a variety of other needs.

<div align="center">
<a href="https://numfocus.org/project/scverse">
  <img
    src="https://raw.githubusercontent.com/numfocus/templates/master/images/numfocus-logo.png"
    width="200"
  >
</a>
</div>

Copyright (c) 2025, Yosef Lab, Weizmann Institute of Science

[anndata]: https://anndata.readthedocs.io/en/latest/
[build-badge]: https://github.com/scverse/scvi-tools/actions/workflows/build.yml/badge.svg
[build-link]: https://github.com/scverse/scvi-tools/actions/workflows/build.yml/
[codebase overview]: https://docs.scvi-tools.org/en/stable/user_guide/background/codebase_overview.html
[conda-badge]: https://img.shields.io/conda/dn/conda-forge/scvi-tools?logo=Anaconda
[conda-link]: https://anaconda.org/conda-forge/scvi-tools
[contributing guide]: https://docs.scvi-tools.org/en/stable/contributing/index.html
[coverage-badge]: https://codecov.io/gh/scverse/scvi-tools/branch/main/graph/badge.svg
[coverage-link]: https://codecov.io/gh/scverse/scvi-tools
[docs-badge]: https://readthedocs.org/projects/scvi/badge/?version=latest
[docs-link]: https://scvi.readthedocs.io/en/stable/?badge=stable
[documentation]: https://docs.scvi-tools.org/
[forum]: https://discourse.scvi-tools.org
[gh-stars-badge]: https://img.shields.io/github/stars/scverse/scvi-tools?style=flat&logo=GitHub&color=blue
[gh-stars-link]: https://github.com/scverse/scvi-tools/stargazers
[issues]: https://github.com/scverse/scvi-tools/issues
[pepy-badge]: https://static.pepy.tech/badge/scvi-tools
[pepy-link]: https://pepy.tech/project/scvi-tools
[pypi-badge]: https://img.shields.io/pypi/v/scvi-tools.svg
[pypi-link]: https://pypi.org/project/scvi-tools
[pyro]: https://pyro.ai/
[pytorch]: https://pytorch.org
[pytorch lightning]: https://lightning.ai/docs/pytorch/stable/
[scanpy]: http://scanpy.readthedocs.io/
[scvi-tools]: https://scvi-tools.org/
[skeleton repository]: https://github.com/scverse/simple-scvi
[user guide]: https://docs.scvi-tools.org/en/stable/user_guide/index.html
