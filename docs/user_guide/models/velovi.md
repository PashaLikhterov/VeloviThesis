# VeloVI

:::{note}
This page now documents both the canonical VeloVI workflow and experimental research extensions.
:::

**VeloVI** (Python class {class}`~scvi.external.VELOVI`) models transcriptional dynamics using a
mixture-based latent variable model, estimating spliced/unspliced kinetics and RNA velocity fields.

## Research directions

We provide two experimental extensions to explore potential improvements proposed in the VeloVI
paper follow-up study:

-   **Latent embedding smoothing** ({class}`~scvi.external.velovi.LatentEmbeddingGraphBuilder`):
    replace the post-hoc kNN velocity graph with a transition matrix derived from the model's latent
    encoder representation after an initial warm-up.
-   **Graph neural encoder** ({class}`~scvi.external.velovi.VELOVIWithGNN`):
    augment the encoder with message passing layers that mix information from a neighborhood graph
    computed on concatenated spliced/unspliced expression.

These additions live in `scvi.external.velovi` and are runnable through the experiment harness in
`scvi.experimental.velovi_improvements`.

## Running benchmark experiments

Download the benchmark datasets cited in :cite:p:`GayosoWeiler23` (pancreas endocrinogenesis,
dentate gyrus, mouse bone marrow, zebrafish late) and place the `.h5ad` files in a directory, e.g.
`data/velovi`.

Use the CLI runner to execute baseline VeloVI, latent smoothing, and the GNN variant:

```bash
python -m scvi.experimental.velovi_improvements.runner data/velovi \
  --output-dir results/velovi_improvements \
  --warmup-epochs 120 \
  --total-epochs 400
```

The command writes a summary table (`velovi_improvements_summary.csv`) containing gene likelihood,
velocity magnitude, local smoothness, and alignment metrics for:

1. Baseline VeloVI velocities.
2. Latent embedding smoothed velocities.
3. GNN-enhanced VeloVI.

Adjust `--datasets` to restrict evaluation to a subset, or tune latent/GNN hidden dimensions via the
remaining CLI flags.

The runner also exposes experimental regularisation knobs and visual diagnostics:

-   `--gnn-neighbor-source both` fuses expression and latent graphs with a learnable gate, and
    `--gnn-attention/--gnn-gate` toggle attention and gating in the message passer.
-   `--velocity-laplacian-weight` and `--velocity-angle-weight` add smoothness and angular
    consistency penalties directly to the training loss (set to small positive values to
    encourage coherent velocity fields).
-   `--stream-embed {pca,umap}` controls the 2D embedding used when saving streamline figures via
    `--plot-results`; UMAP relies on `umap-learn` and falls back to PCA if the package is missing.

```{topic} Tutorials:

-   {doc}`/tutorials/notebooks/scrna/velovi`
```
