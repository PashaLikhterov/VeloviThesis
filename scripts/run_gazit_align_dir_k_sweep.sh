#!/usr/bin/env bash
set -euo pipefail

# Submit the Gazit "align-dir" transformer config for multiple latent kNN sizes.
#
# Default sweep: k ∈ {15, 25, 45}
#
# Typical usage:
#   RUN_GROUP=gazit_ablation ./scripts/run_gazit_align_dir_k_sweep.sh
#
# Override:
#   K_VALUES="10 15 30" OUTPUT_BASE=$HOME/results/velovi_gazit_ablation/align-dir ./scripts/run_gazit_align_dir_k_sweep.sh

JOB_PREFIX="${JOB_PREFIX:-velovi-gazit-align-dir-k}"
WORKSPACE="${WORKSPACE:-$HOME/scvi-tools}"
DATA_DIR="${DATA_DIR:-$HOME/scvi-tools/data}"
OUTPUT_BASE="${OUTPUT_BASE:-${WORKSPACE}/results/velovi_gazit_ablation/align-dir}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${WORKSPACE}/checkpoints}"

CONDA_ENV="${CONDA_ENV:-velovi-gnn}"

CPUS="${CPUS:-64}"
MEMORY="${MEMORY:-128G}"
GPUS="${GPUS:-1}"
SCVELO_N_JOBS="${SCVELO_N_JOBS:-32}"

WARMUP_EPOCHS="${WARMUP_EPOCHS:-5}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-256}"

LATENT_DIM="${LATENT_DIM:-10}"
HIDDEN_DIM="${HIDDEN_DIM:-256}"
GNN_HIDDEN_DIM="${GNN_HIDDEN_DIM:-128}"
GNN_DROPOUT="${GNN_DROPOUT:-0.1}"

GNN_CONTINUITY_WEIGHT="${GNN_CONTINUITY_WEIGHT:-0.0}"
GNN_CONTINUITY_HORIZON="${GNN_CONTINUITY_HORIZON:-1.0}"
VELOCITY_LAPLACIAN_WEIGHT="${VELOCITY_LAPLACIAN_WEIGHT:-0.05}"
VELOCITY_ANGLE_WEIGHT="${VELOCITY_ANGLE_WEIGHT:-0.02}"

STREAM_EMBED="${STREAM_EMBED:-umap}"

TRANSFORMER_EPOCHS="${TRANSFORMER_EPOCHS:-35}"
TRANSFORMER_HIDDEN_DIM="${TRANSFORMER_HIDDEN_DIM:-256}"
TRANSFORMER_LAYERS="${TRANSFORMER_LAYERS:-3}"
TRANSFORMER_HEADS="${TRANSFORMER_HEADS:-8}"
TRANSFORMER_DROPOUT="${TRANSFORMER_DROPOUT:-0.1}"
TRANSFORMER_BATCH_SIZE="${TRANSFORMER_BATCH_SIZE:-128}"
TRANSFORMER_LR="${TRANSFORMER_LR:-1e-3}"

# "align-dir" weights (matches your command).
W_ALIGN="${W_ALIGN:-1.0}"
W_SMOOTH="${W_SMOOTH:-0.0}"
W_SMOOTH_SAME="${W_SMOOTH_SAME:-0.0}"
W_DIR="${W_DIR:-0.7}"
W_CELLTYPE="${W_CELLTYPE:-0.0}"
W_CELLTYPE_DIR="${W_CELLTYPE_DIR:-0.0}"
W_CELLTYPE_MAG="${W_CELLTYPE_MAG:-0.0}"
W_BOUNDARY_ALIGN="${W_BOUNDARY_ALIGN:-0.0}"
W_BOUNDARY_CONTRAST="${W_BOUNDARY_CONTRAST:-0.0}"
W_SUPERVISED="${W_SUPERVISED:-0.0}"
W_AUX_CLUSTER="${W_AUX_CLUSTER:-0.0}"

TRANSFORMER_NEIGHBOR_MAX_DISTANCE="${TRANSFORMER_NEIGHBOR_MAX_DISTANCE:-4.0}"
TRANSFORMER_MAX_NEIGHBORS="${TRANSFORMER_MAX_NEIGHBORS:-8}"

WANDB_PROJECT="${WANDB_PROJECT:-RNA-Velocity}"
RUN_GROUP="${RUN_GROUP:-gazit_ablation}"
SAVE_FIGURES_LOCALLY="${SAVE_FIGURES_LOCALLY:-1}"

K_VALUES_STR="${K_VALUES:-15 25 45}"
read -r -a K_VALUES <<< "${K_VALUES_STR}"

sanitize_runai_name() {
  echo "$1" | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9-]+/-/g; s/^-+//; s/-+$//; s/-+/-/g'
}

LOCAL_FIG_FLAG=()
if [[ "${SAVE_FIGURES_LOCALLY}" == "0" ]]; then
  LOCAL_FIG_FLAG=(--disable-local-figures)
fi

for k in "${K_VALUES[@]}"; do
  job_name="${JOB_PREFIX}${k}"
  job_safe="$(sanitize_runai_name "${job_name}-2")"
  output_dir="${OUTPUT_BASE}/k${k}"

  mkdir -p "${output_dir}" || true

  echo "[VELOVI][GAZIT][ALIGN-DIR] submit ${job_name} (k=${k}) -> ${output_dir}"

  runai-bgu submit cmd \
    -n "${job_safe}" \
    -c "${CPUS}" \
    -m "${MEMORY}" \
    -g "${GPUS}" \
    --conda "${CONDA_ENV}" \
    --working-dir "${WORKSPACE}" \
    -- "
      python -m scvi.experimental.velovi_improvements.runner \
        ${DATA_DIR} \
        --datasets gazit \
        --output-dir ${output_dir} \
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
        --latent-metric-n-neighbors ${k} \
        --checkpoint-dir ${CHECKPOINT_DIR} \
        --use-wandb \
        --wandb-project \"${WANDB_PROJECT}\" \
        --wandb-run-group \"${RUN_GROUP}\" \
        --plot-results \
        ${LOCAL_FIG_FLAG[*]}
    "
done

