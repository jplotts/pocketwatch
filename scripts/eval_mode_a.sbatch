#!/bin/bash -l
#SBATCH --job-name=pw-eval-a
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Mode A: encode the enzyme pool with CLIPZyme's published checkpoint
#
# Produces the hidden representations the analysis step turns into the
# published tables. No training: from_checkpoint is true and train is false,
# so this is one forward pass per enzyme.
#
# Required environment (make eval-a sets these):
#   DATA_DIR        staged inputs: checkpoint, ESM weights, sequences
#   STRUCTURES_DIR  the v6 structures
#   SIF             the image
# Optional:
#   DATASETS_DIR    the index set bound over /home/datasets. Point it at
#                   datasets-smoke for a short run: the pool is whatever
#                   alphafold_enzymes.p lists, so a shorter index is the only
#                   difference between the smoke run and the real one.
#   PW_RESULTS      where results are written
#
#   sbatch scripts/eval_mode_a.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the staged data directory}"
STRUCTURES_DIR="${STRUCTURES_DIR:?set STRUCTURES_DIR to the structures directory}"
CONFIG="${CONFIG:-configs/eval_mode_a.json}"
DATASETS_DIR="${DATASETS_DIR:-${DATA_DIR}/datasets}"

# Paths the config refers to as ${PW_*}. Exported so the container sees them.
export PW_DATA="${DATA_DIR}"
export PW_RESULTS="${PW_RESULTS:-${DATA_DIR}/results/mode-a}"
export PW_GRAPHS="${DATA_DIR}/graphs"
export PW_STRUCTURES_V4="${DATA_DIR}/structures-v4-links"
export PW_WORKERS="${SLURM_CPUS_PER_TASK:-8}"

# wandb is the logger in the published config and we keep it, but a compute
# node should not be reaching out to a service mid-run. Offline writes the
# same records to disk.
export WANDB_MODE=offline
export WANDB_DIR="${PW_RESULTS}/wandb"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "config:   ${CONFIG}"
echo "data:     ${PW_DATA}"
echo "links:    ${PW_STRUCTURES_V4}"
echo "datasets: ${DATASETS_DIR}"
echo "results:  ${PW_RESULTS}"
echo "workers:  ${PW_WORKERS}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "${PW_RESULTS}" "${WANDB_DIR}" "${PW_GRAPHS}/processed"

module purge
module load singularity

# --nv for the GPU. DATA_DIR is bound writable because results are written
# inside it. The datasets subdirectory is bound over /home/datasets, which is
# where enzyme_screening.py:134-149 looks for its index pickles -- binding
# satisfies those hardcoded paths without editing the pinned source.
singularity exec --nv \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    --bind "${STRUCTURES_DIR}:${STRUCTURES_DIR}:ro" \
    --bind "${DATASETS_DIR}:/home/datasets:ro" \
    "${SIF}" \
    python3 "${SLURM_SUBMIT_DIR:-.}/scripts/run_eval.py" \
        --config "${SLURM_SUBMIT_DIR:-.}/${CONFIG}" \
        --results-dir "${PW_RESULTS}"

echo "finished: $(date -Is)"
du -sh "${PW_RESULTS}"
