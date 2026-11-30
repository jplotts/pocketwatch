#!/bin/bash -l
#SBATCH --job-name=pw-bulk
#SBATCH --partition=batch
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# CA-filter the AlphaFold Swiss-Prot archive (plan item 1.7, stage 2 of 2).
#
# Replaces the per-accession fetch, which AFDB rate-limited at HTTP 429 after
# ~5,700 of 261,907 requests. Reads the archive download_bulk.sbatch left on
# disk, so this job does no network I/O at all.
#
# No GPU, and all 16 cores go to Biopython parsing, which is the only cost
# left. Structures already written come back 'cached' and are not re-parsed,
# so a timeout here is resumed by resubmitting.
#
# Required environment (make bulk-remote sets these):
#   DATA_DIR        staged external inputs; holds uniprot2sequence.p
#   STRUCTURES_DIR  where structures, manifest and the remainder list are written
#   BULK_TAR        the archive, from download_bulk.sbatch
#   SIF             the image
#
#   sbatch scripts/fetch_bulk.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the staged data directory}"
STRUCTURES_DIR="${STRUCTURES_DIR:?set STRUCTURES_DIR to the output directory}"
BULK_TAR="${BULK_TAR:?set BULK_TAR to the downloaded archive}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-16}}"
AFDB_VERSION="${AFDB_VERSION:-6}"

# Node-local scratch for the decompressed intermediate. Keeping it off the
# parallel filesystem is worth roughly a factor of five: the first attempt
# averaged 1.15 s per structure writing it to shared storage, against ~0.2 s
# for the same parse.
TMP_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "data:     ${DATA_DIR}"
echo "out:      ${STRUCTURES_DIR}"
echo "archive:  ${BULK_TAR}"
echo "tmp:      ${TMP_DIR}"
echo "workers:  ${WORKERS}"

mkdir -p "${STRUCTURES_DIR}"

module purge
module load singularity

# No --nv: no GPU is requested or needed. DATA_DIR is bound writable because
# STRUCTURES_DIR lives inside it; every later stage binds it :ro.
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/fetch_bulk.py \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${STRUCTURES_DIR}" \
        --manifest "${STRUCTURES_DIR}/manifest-bulk.csv" \
        --remaining-out "${STRUCTURES_DIR}/remaining.txt" \
        --tar-file "${BULK_TAR}" \
        --tmp-dir "${TMP_DIR}" \
        --version "${AFDB_VERSION}" \
        --workers "${WORKERS}"

echo "finished: $(date -Is)"
du -sh "${STRUCTURES_DIR}"
