#!/bin/bash -l
#SBATCH --job-name=pw-verify
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=0-00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Prove the container runs correctly on a GPU node.
#
# The directives above are deliberate:
#   --time        never rely on the site default; it is often far shorter than
#                 you expect
#   --mem         likewise — site defaults are commonly a couple of gigabytes
#   --cpus 4      not 16 — a free GPU is unusable on a node with too few idle
#                 cores, and large core requests sit in the queue
#
# Partition and GPU feature names are site-specific, so they are not hardcoded
# here. `make verify-remote` passes --partition and --constraint from
# config.mk, and command-line options override the directives above. To pick a
# particular card by hand:
#
#   sbatch --constraint="<feature>" scripts/verify_env.sbatch
#
# Submit from the repository root on the cluster. `logs/` must already exist;
# Slurm opens --output at launch and fails if it does not. `make verify-remote`
# creates it.
#
#   sbatch scripts/verify_env.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:   $(date -Is)"
echo "sif:       ${SIF}"
echo "partition: ${SLURM_JOB_PARTITION:-?}"
echo "gpus:      ${SLURM_GPUS_ON_NODE:-?}"

if [[ ! -f "${SIF}" ]]; then
    echo "ERROR: ${SIF} not found. Build it first (see apptainer/base.def)." >&2
    exit 2
fi

module purge
module load singularity

# --nv is required: without it the container sees no GPU, and the failure looks
# like a driver problem rather than a missing flag.
singularity exec --nv "${SIF}" \
    python3 /opt/pocketwatch/verify_env.py \
        --json "logs/verify-${SLURM_JOB_ID:-local}.json"

echo "finished:  $(date -Is)"
