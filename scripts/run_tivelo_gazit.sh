#!/usr/bin/env bash
set -euo pipefail

# Run standalone TIVelo on a local .h5ad file (e.g. "gazit") via Run:AI.
#
# Required:
#   INPUT_PATH=/path/to/gazit_processed.h5ad
#
# Typical usage:
#   INPUT_PATH=$HOME/data/gazit_processed.h5ad \
#   DATASET_NAME=gazit \
#   GROUP_KEY=cell_type \
#   EMBED_KEY=X_umap \
#   PREPROCESS=0 \
#   ./scripts/run_tivelo_gazit.sh

JOB_NAME="${JOB_NAME:-tivelo-gazit}"
WORKSPACE="${WORKSPACE:-$HOME/scvi-tools}"
CONDA_ENV="${CONDA_ENV:-velovi-gnn}"
PYTHONNOUSERSITE="${PYTHONNOUSERSITE:-1}"

INPUT_PATH="${INPUT_PATH:?Set INPUT_PATH=/path/to/gazit.h5ad}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE}/results/tivelo_gazit}"
DATASET_NAME="${DATASET_NAME:-gazit}"

SPLICED_LAYER="${SPLICED_LAYER:-Ms}"
UNSPLICED_LAYER="${UNSPLICED_LAYER:-Mu}"
GROUP_KEY="${GROUP_KEY:-cell_type}"
EMBED_KEY="${EMBED_KEY:-X_umap}"

# Set PREPROCESS=0 if INPUT_PATH is already processed (recommended for *_processed.h5ad files).
PREPROCESS="${PREPROCESS:-0}"

# TIVelo params (defaults match the "dentate original parameters" you shared)
LOSS_FUN="${LOSS_FUN:-mse}"
ONLY_S="${ONLY_S:-0}"
CONSTRAIN="${CONSTRAIN:-1}"
ALPHA_1="${ALPHA_1:-1.0}"
ALPHA_2="${ALPHA_2:-0.1}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
N_EPOCHS="${N_EPOCHS:-100}"
FILTER_GENES="${FILTER_GENES:-1}"
TREE_GENE="${TREE_GENE:-Cplx2}"
SHOW_DTI="${SHOW_DTI:-1}"
ADJUST_DTI="${ADJUST_DTI:-0}"

RESOLUTION="${RESOLUTION:-0.6}"
NJOBS="${NJOBS:-32}"
THRESHOLD="${THRESHOLD:-0.1}"
THRESHOLD_TRANS="${THRESHOLD_TRANS:-1.0}"
T1="${T1:-0.1}"
T2="${T2:-1.0}"
DEVICE="${DEVICE:-cuda}"

CPUS="${CPUS:-32}"
MEMORY="${MEMORY:-128G}"
GPUS="${GPUS:-1}"

PREPROCESS_FLAG="--no-preprocess"
if [[ "${PREPROCESS}" == "1" ]]; then
  PREPROCESS_FLAG=""
fi

ONLY_S_FLAG=""
if [[ "${ONLY_S}" == "1" ]]; then
  ONLY_S_FLAG="--only-s"
fi

CONSTRAIN_FLAG=""
if [[ "${CONSTRAIN}" == "0" ]]; then
  CONSTRAIN_FLAG="--no-constrain"
fi

FILTER_GENES_FLAG=""
if [[ "${FILTER_GENES}" == "1" ]]; then
  FILTER_GENES_FLAG="--filter-genes"
fi

SHOW_FIG_FLAG="--no-show-fig"
if [[ "${SHOW_FIG:-0}" == "1" ]]; then
  SHOW_FIG_FLAG=""
fi

CLUSTER_EDGES_ARGS="${CLUSTER_EDGES_ARGS:-}"

runai-bgu submit cmd \
  -n "${JOB_NAME//_/-}" \
  -c "${CPUS}" \
  -m "${MEMORY}" \
  -g "${GPUS}" \
  --conda "${CONDA_ENV}" \
  --working-dir "${WORKSPACE}" \
  -- "
    PYTHONNOUSERSITE=${PYTHONNOUSERSITE} python -m scvi.experimental.velovi_improvements.run_tivelo \
      ${INPUT_PATH} \
      --output-dir ${OUTPUT_DIR} \
      --dataset-name ${DATASET_NAME} \
      --spliced-layer ${SPLICED_LAYER} \
      --unspliced-layer ${UNSPLICED_LAYER} \
      --group-key ${GROUP_KEY} \
      --embedding-key ${EMBED_KEY} \
      --resolution ${RESOLUTION} \
      --njobs ${NJOBS} \
      --device ${DEVICE} \
      --start-mode stochastic \
      --rev-stat mean \
      --threshold ${THRESHOLD} \
      --threshold-trans ${THRESHOLD_TRANS} \
      --t1 ${T1} \
      --t2 ${T2} \
      --loss-fun ${LOSS_FUN} \
      ${ONLY_S_FLAG} \
      ${CONSTRAIN_FLAG} \
      --alpha-1 ${ALPHA_1} \
      --alpha-2 ${ALPHA_2} \
      --batch-size ${BATCH_SIZE} \
      --n-epochs ${N_EPOCHS} \
      ${FILTER_GENES_FLAG} \
      ${PREPROCESS_FLAG} \
      --min-shared-counts 30 \
      --n-top-genes 2000 \
      --n-pcs 30 \
      --n-neighbors 30 \
      ${SHOW_FIG_FLAG} \
      ${CLUSTER_EDGES_ARGS}
  "
