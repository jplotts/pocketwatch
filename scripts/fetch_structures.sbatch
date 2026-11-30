#!/bin/bash -l
#SBATCH --job-name=pw-fetch
#SBATCH --partition=batch
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Fetch the accessions the Swiss-Prot archive did not carry (plan item 1.7).
#
# Runs after download_bulk + fetch_bulk, which covered 94.59% of the pool. The
# ~14k left are TrEMBL entries, which exist only as individual files.
#
# Deliberately slow. AFDB's rate limit is CDN-enforced and unpublished, and an
# unpaced 8-worker run was cut off with HTTP 429 after ~5,700 requests, losing
# 256,004 accessions. Two workers at 3 requests/second finishes ~14k in about
# 80 minutes, which is well inside the walltime, so there is nothing to buy by
# going faster.
#
# No --ids: the job walks the whole pool, so the structures already on disk are
# counted as 'cached' and --max-drop-frac measures loss against the real
# denominator. Cached accessions return before any pacing, so the walk costs
# stat calls, not requests. The output is one manifest describing the pool.
#
# Required environment (make fetch-remote sets these):
#   DATA_DIR        staged external inputs; holds uniprot2sequence.p (read-only)
#   STRUCTURES_DIR  where structures and manifest.csv are written
#   SIF             the image
#
#   sbatch scripts/fetch_structures.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the staged data directory}"
STRUCTURES_DIR="${STRUCTURES_DIR:?set STRUCTURES_DIR to the output directory}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-2}}"
AFDB_VERSION="${AFDB_VERSION:-6}"
RATE="${RATE:-3}"
RETRIES="${RETRIES:-5}"

# Node-local scratch for the downloaded intermediate; see fetch_bulk.sbatch.
TMP_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "data:     ${DATA_DIR}"
echo "out:      ${STRUCTURES_DIR}"
echo "tmp:      ${TMP_DIR}"
echo "pacing:   ${WORKERS} workers at ${RATE}/s, ${RETRIES} retries"

mkdir -p "${STRUCTURES_DIR}"

module purge
module load singularity

# No --nv: no GPU is requested or needed. --bind makes the data visible, since
# only home and cwd are mounted by default.
#
# This is the one job that binds DATA_DIR writable, because STRUCTURES_DIR lives
# inside it. Every later stage binds it :ro, so nothing downstream can modify an
# input it is supposed to be reading.
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/fetch_structures.py \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${STRUCTURES_DIR}" \
        --manifest "${STRUCTURES_DIR}/manifest.csv" \
        --version "${AFDB_VERSION}" \
        --workers "${WORKERS}" \
        --rate "${RATE}" \
        --retries "${RETRIES}" \
        --tmp-dir "${TMP_DIR}"

echo "finished: $(date -Is)"
du -sh "${STRUCTURES_DIR}"
