#!/usr/bin/env bash

set -euo pipefail

JOB_NAME="velovi-pancreas"
SAVE_FIGURES_LOCALLY="${SAVE_FIGURES_LOCALLY:-1}"
WORKSPACE="$HOME/scvi-tools"
DATA_DIR="$HOME/scvi-tools/velovi_datasets"
OUTPUT_DIR="${WORKSPACE}/results/velovi_pancreas"

CONDA_ENV="velovi-gnn"

runai-bgu submit cmd \
  -n "${JOB_NAME//_/-}" \
  -c 32 \
  -m 32G \
  -g 1 \
  --conda ${CONDA_ENV} \
  --working-dir "${WORKSPACE}" \
  -- "
    python -m scvi.experimental.velovi_improvements.runner \
      ${DATA_DIR} \
      --datasets pancreas_endocrinogenesis \
      --output-dir ${OUTPUT_DIR} \
      --warmup-epochs 120 \
      --total-epochs 400 \
      --batch-size 256 \
      --latent-dim 10 \
      --hidden-dim 256 \
      --gnn-hidden-dim 128 \
      --gnn-dropout 0.1 \
      --num-workers 0 \
      --gnn-neighbor-source both \
      --gnn-attention \
      --gnn-gate \
      --skip-preprocess \
      --enable-gnn-latent \
      --plot-results \
          $( [[ "${SAVE_FIGURES_LOCALLY}" == "0" ]] && echo "--disable-local-figures" )
  "
