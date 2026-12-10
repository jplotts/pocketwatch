#!/bin/bash -l
#SBATCH --job-name=pw-prep
#SBATCH --partition=batch
#SBATCH --time=0-02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Everything the eval needs that is derived rather than uploaded
#
# Four steps, all idempotent, so this can be re-run after the structure set
# changes:
#   1. the four index pickles enzyme_screening.py opens unconditionally
#   2. the pocket index, and an index set restricted to the enzymes that have
#      a pocket -- the pool modes B, C and D can run on
#   3. a directory of v4-named symlinks, since the dataset hardcodes that
#      version in the filename it builds
#
# A batch job rather than login-node commands: 261k symlinks is a lot of
# metadata traffic to put on a shared login node.
#
# Required environment (make prep-remote sets these):
#   DATA_DIR        holds uniprot2sequence.p, datasets/ and the link directory
#   STRUCTURES_DIR  the v6 structures and manifest.csv
#   POCKET_INFO     EnzymeCAGE's pockets/pocket_info.csv
#   SIF             the image
#
#   sbatch scripts/prepare_eval.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the staged data directory}"
STRUCTURES_DIR="${STRUCTURES_DIR:?set STRUCTURES_DIR to the structures directory}"
LINK_DIR="${LINK_DIR:-${DATA_DIR}/structures-v4-links}"
POCKET_INFO="${POCKET_INFO:?set POCKET_INFO to EnzymeCAGE pocket_info.csv}"
POCKETS="${POCKETS:-${DATA_DIR}/pockets.p}"
POOL_LIST="${POOL_LIST:-${DATA_DIR}/pocket_pool.txt}"
# A second, short index set for the smoke run. The links are shared: they are
# just names for structures, and a 200-enzyme run uses 200 of them.
SMOKE_N="${SMOKE_N:-200}"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "data:     ${DATA_DIR}"
echo "links:    ${LINK_DIR}"

mkdir -p "${DATA_DIR}/datasets" "${DATA_DIR}/datasets-smoke" \
         "${DATA_DIR}/datasets-pocket" "${DATA_DIR}/datasets-pocket-smoke" \
         "${LINK_DIR}"

module purge
module load singularity

echo
echo "--- index pickles ---"
# --structures-dir makes the manifest's claim checkable: if a recorded id has
# no file, the pool would shrink silently at load time instead.
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/make_indexes.py \
        --manifest "${STRUCTURES_DIR}/manifest.csv" \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${DATA_DIR}/datasets" \
        --structures-dir "${STRUCTURES_DIR}"

echo
echo "--- index pickles (smoke subset) ---"
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/make_indexes.py \
        --manifest "${STRUCTURES_DIR}/manifest.csv" \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${DATA_DIR}/datasets-smoke" \
        --structures-dir "${STRUCTURES_DIR}" \
        --limit "${SMOKE_N}"

echo
echo "--- pocket index ---"
# The size floor, the 1..N numbering check and the bounds check all happen
# here, so a pocket that cannot be turned into a graph is dropped by name now
# rather than raising mid-run.
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/make_pockets.py \
        --pocket-info "${POCKET_INFO}" \
        --structures-dir "${STRUCTURES_DIR}" \
        --out "${POCKETS}" \
        --pool-list "${POOL_LIST}"

echo
echo "--- index pickles (pocket pool) ---"
# Same four pickles, restricted to the enzymes that have a usable pocket. The
# pool is whatever alphafold_enzymes.p lists, so this is the only difference
# between a mode B run and a mode A run over the same subset.
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/make_indexes.py \
        --manifest "${STRUCTURES_DIR}/manifest.csv" \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${DATA_DIR}/datasets-pocket" \
        --structures-dir "${STRUCTURES_DIR}" \
        --restrict-to "${POOL_LIST}"

echo
echo "--- index pickles (pocket pool, smoke subset) ---"
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/make_indexes.py \
        --manifest "${STRUCTURES_DIR}/manifest.csv" \
        --sequences "${DATA_DIR}/uniprot2sequence.p" \
        --out-dir "${DATA_DIR}/datasets-pocket-smoke" \
        --structures-dir "${STRUCTURES_DIR}" \
        --restrict-to "${POOL_LIST}" \
        --limit "${SMOKE_N}"

echo
echo "--- v4 name links ---"
singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    "${SIF}" \
    python3 scripts/link_v4_names.py \
        --structures-dir "${STRUCTURES_DIR}" \
        --link-dir "${LINK_DIR}"

echo
echo "finished: $(date -Is)"
ls -1 "${DATA_DIR}/datasets"
echo "links: $(ls -1 "${LINK_DIR}" | wc -l)"
echo "smoke: ${SMOKE_N} enzymes in ${DATA_DIR}/datasets-smoke"
echo "pockets: $(wc -l < "${POOL_LIST}") enzymes in ${POCKETS}"
