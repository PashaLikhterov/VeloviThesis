#!/usr/bin/env bash
set -euo pipefail

# Transformer loss ablation job for the "gazit" dataset.
#
# Design goals:
# - Use the same Run:AI + `--conda` execution style as other scripts (no `conda run`, no env bootstrapping).
# - No PAGA, no TIVelo (HSCs context).
# - Submit ONE job per invocation (set `ABLATION=...` to choose the loss mix).
#
# Example:
#   ABLATION=align_only RUN_GROUP=gazit_ablation ./scripts/run_gazit_transformer_ablation.sh
#
# Submit a sweep:
#   for a in full align_only smooth_only dir_only celltype_only align-smooth align-dir smooth-dir; do
#     ABLATION=$a RUN_GROUP=gazit_ablation JOB_NAME="velovi-gazit-ablation-$a" ./scripts/run_gazit_transformer_ablation.sh
#   done

ABLATION="${ABLATION:-full}"

JOB_NAME="${JOB_NAME:-velovi-gazit-ablation-${ABLATION}}"
SAVE_FIGURES_LOCALLY="${SAVE_FIGURES_LOCALLY:-1}"
WORKSPACE="${WORKSPACE:-$HOME/scvi-tools}"
DATA_DIR="${DATA_DIR:-$HOME/scvi-tools/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${WORKSPACE}/results/velovi_gazit_ablation}"
CONDA_ENV="${CONDA_ENV:-velovi-gnn}"

CPUS="${CPUS:-64}"
MEMORY="${MEMORY:-128G}"
GPUS="${GPUS:-1}"
SCVELO_N_JOBS="${SCVELO_N_JOBS:-32}"

WARMUP_EPOCHS="${WARMUP_EPOCHS:-120}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-400}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LATENT_METRIC_NN="${LATENT_METRIC_NN:-15}"

LATENT_DIM="${LATENT_DIM:-10}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
GNN_HIDDEN_DIM="${GNN_HIDDEN_DIM:-128}"
GNN_DROPOUT="${GNN_DROPOUT:-0.1}"

TRANSFORMER_EPOCHS="${TRANSFORMER_EPOCHS:-15}"
TRANSFORMER_HIDDEN_DIM="${TRANSFORMER_HIDDEN_DIM:-256}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-3}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-8}"
TRANSFORMER_DROPOUT="${TRANSFORMER_DROPOUT:-0.1}"
TRANSFORMER_BATCH_SIZE="${TRANSFORMER_BATCH_SIZE:-128}"
TRANSFORMER_LR="${TRANSFORMER_LR:-1e-3}"
TRANSFORMER_NEIGHBOR_MAX_DISTANCE="${TRANSFORMER_NEIGHBOR_MAX_DISTANCE:-4.0}"
TRANSFORMER_MAX_NEIGHBORS="${TRANSFORMER_MAX_NEIGHBORS:-8}"
STREAM_EMBED="${STREAM_EMBED:-umap}"

VELOCITY_LAPLACIAN_WEIGHT="${VELOCITY_LAPLACIAN_WEIGHT:-0.05}"
VELOCITY_ANGLE_WEIGHT="${VELOCITY_ANGLE_WEIGHT:-0.02}"
GNN_CONTINUITY_WEIGHT="${GNN_CONTINUITY_WEIGHT:-0.0}"
GNN_CONTINUITY_HORIZON="${GNN_CONTINUITY_HORIZON:-1.0}"

WANDB_PROJECT="${WANDB_PROJECT:-RNA-Velocity}"
RUN_GROUP="${RUN_GROUP:-gazit_ablation}"

# Default weights ("full")
W_ALIGN="${W_ALIGN:-1.0}"
W_SMOOTH="${W_SMOOTH:-0.1}"
W_SMOOTH_SAME="${W_SMOOTH_SAME:-0.2}"
W_DIR="${W_DIR:-0.7}"
W_CELLTYPE="${W_CELLTYPE:-0.5}"
W_CELLTYPE_DIR="${W_CELLTYPE_DIR:-0.35}"
W_CELLTYPE_MAG="${W_CELLTYPE_MAG:-0.5}"
W_AUX_CLUSTER="${W_AUX_CLUSTER:-0.2}"

# No PAGA/TIVelo in this ablation script.
W_BOUNDARY_ALIGN="0.0"
W_BOUNDARY_CONTRAST="0.0"
W_SUPERVISED="0.0"

case "${ABLATION}" in
  full)
    ;;
  align_only)
    W_SMOOTH="0.0"; W_SMOOTH_SAME="0.0"; W_DIR="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  smooth_only)
    W_ALIGN="0.0"; W_DIR="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  dir_only)
    W_ALIGN="0.0"; W_SMOOTH="0.0"; W_SMOOTH_SAME="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  celltype_only)
    W_ALIGN="0.0"; W_SMOOTH="0.0"; W_SMOOTH_SAME="0.0"; W_DIR="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  align-smooth)
    W_DIR="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  align-dir)
    W_SMOOTH="0.0"; W_SMOOTH_SAME="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  smooth-dir)
    W_ALIGN="0.0"; W_CELLTYPE="0.0"; W_CELLTYPE_DIR="0.0"; W_CELLTYPE_MAG="0.0"; W_AUX_CLUSTER="0.0"
    ;;
  *)
    echo "[WARN] Unknown ABLATION='${ABLATION}', running with full weights."
    ;;
esac

# Run:AI workload names must be lowercase alphanumeric or hyphen only.
JOB_NAME_SAFE="$(echo "${JOB_NAME}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9-]+/-/g; s/^-+//; s/-+$//; s/-+/-/g')"
OUT_DIR_SAFE="${OUTPUT_DIR}/$(echo "${ABLATION}" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9-]+/-/g; s/^-+//; s/-+$//; s/-+/-/g')"

runai-bgu submit cmd \
  -n "${JOB_NAME_SAFE}" \
  -c "${CPUS}" \
  -m "${MEMORY}" \
  -g "${GPUS}" \
  --conda "${CONDA_ENV}" \
  --working-dir "${WORKSPACE}" \
  -- "
   python -m scvi.experimental.velovi_improvements.runner \
          ${DATA_DIR} \
          --datasets gazit \
          --output-dir ${OUT_DIR_SAFE} \
          --warmup-epochs ${WARMUP_EPOCHS} \
          --skip-preprocess \
          --total-epochs ${TOTAL_EPOCHS} \
          --batch-size ${BATCH_SIZE} \
          --latent-dim ${LATENT_DIM} \
          --hidden-dim ${HIDDEN_DIM} \
          --gnn-hidden-dim ${GNN_HIDDEN_DIM} \
          --gnn-dropout ${GNN_DROPOUT} \
          --num-workers 0 \
          --gnn-neighbor-source both \
          --gnn-attention \
          --gnn-gate \
          --enable-gnn-latent \
          --gnn-continuity-weight ${GNN_CONTINUITY_WEIGHT} \
          --gnn-continuity-horizon ${GNN_CONTINUITY_HORIZON} \
          --velocity-laplacian-weight ${VELOCITY_LAPLACIAN_WEIGHT} \
          --velocity-angle-weight ${VELOCITY_ANGLE_WEIGHT} \
          --stream-embed ${STREAM_EMBED} \
          --enable-transformer-refinement \
          --transformer-epochs ${TRANSFORMER_EPOCHS} \
          --transformer-hidden-dim ${TRANSFORMER_HIDDEN_DIM} \
          --transformer-layers ${TRANSFORMER_LAYERS} \
          --transformer-heads ${TRANSFORMER_HEADS} \
          --transformer-dropout ${TRANSFORMER_DROPOUT} \
          --transformer-batch-size ${TRANSFORMER_BATCH_SIZE} \
          --transformer-learning-rate ${TRANSFORMER_LR} \
          --transformer-weight-alignment ${W_ALIGN} \
          --transformer-weight-smooth ${W_SMOOTH} \
          --transformer-weight-smooth-same ${W_SMOOTH_SAME} \
          --transformer-weight-direction ${W_DIR} \
          --transformer-weight-celltype ${W_CELLTYPE} \
          --transformer-weight-celltype-dir ${W_CELLTYPE_DIR} \
          --transformer-weight-celltype-mag ${W_CELLTYPE_MAG} \
          --transformer-weight-boundary-align ${W_BOUNDARY_ALIGN} \
          --transformer-weight-boundary-contrast ${W_BOUNDARY_CONTRAST} \
          --transformer-weight-supervised ${W_SUPERVISED} \
          --transformer-aux-cluster-loss-weight ${W_AUX_CLUSTER} \
          --transformer-neighbor-max-distance ${TRANSFORMER_NEIGHBOR_MAX_DISTANCE} \
          --transformer-max-neighbors ${TRANSFORMER_MAX_NEIGHBORS} \
          --scvelo-n-jobs ${SCVELO_N_JOBS} \
          --latent-metric-n-neighbors ${LATENT_METRIC_NN} \
          --checkpoint-dir ${WORKSPACE}/checkpoints \
          --use-wandb \
          --wandb-project \"${WANDB_PROJECT}\" \
          --wandb-run-group \"${RUN_GROUP}\" \
          --plot-results \
          $( [[ \"${SAVE_FIGURES_LOCALLY}\" == \"0\" ]] && echo \"--disable-local-figures\" )
  "

