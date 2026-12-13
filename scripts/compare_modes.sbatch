#!/bin/bash -l
#SBATCH --job-name=pw-compare
#SBATCH --partition=batch
#SBATCH --time=0-04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Score every mode that has results against the others
#
# A batch job rather than a command so it can be chained behind the runs with
# --dependency=afterok: the comparison is what you want waiting in the morning,
# not something to remember to launch.
#
# Only the modes whose results exist are compared, so this is safe to chain
# behind a subset of the runs. Mode A is required as the baseline.
#
# Required environment (make compare-remote sets these):
#   DATA_DIR  holds results/ and ec2uniprot.p
#   SIF       the image
# Optional:
#   QUERIES   how many query enzymes to score (default 2000)
#   OUT       the CSV to write
#
#   sbatch scripts/compare_modes.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DATA_DIR="${DATA_DIR:?set DATA_DIR to the staged data directory}"
QUERIES="${QUERIES:-2000}"
OUT="${OUT:-${DATA_DIR}/results/mode_comparison.csv}"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"

# One --mode argument per run that actually produced hiddens. A mode whose job
# failed or was cancelled is left out with a warning rather than failing the
# comparison, so a partial night still yields a result.
ARGS=()
for mode in a b c d; do
    dir="${DATA_DIR}/results/mode-${mode}"
    if [ -d "${dir}" ] && [ -n "$(find "${dir}" -name '*.hiddens' -print -quit)" ]; then
        ARGS+=(--mode "$(echo "${mode}" | tr 'a-z' 'A-Z')=${dir}")
        echo "found:    mode ${mode} -> ${dir}"
    else
        echo "SKIP:     mode ${mode} has no hiddens under ${dir}"
    fi
done

if [ "${#ARGS[@]}" -lt 4 ]; then
    echo "ERROR: need at least two modes with results; found $(( ${#ARGS[@]} / 2 ))" >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT}")"

module purge
module load singularity

singularity exec \
    --bind "${DATA_DIR}:${DATA_DIR}" \
    --bind "${SLURM_SUBMIT_DIR:-$PWD}:${SLURM_SUBMIT_DIR:-$PWD}" \
    "${SIF}" \
    python3 "${SLURM_SUBMIT_DIR:-.}/scripts/compare_modes.py" \
        "${ARGS[@]}" \
        --ec2uniprot "${DATA_DIR}/ec2uniprot.p" \
        --queries "${QUERIES}" \
        --out "${OUT}"

echo "finished: $(date -Is)"
echo
echo "Summary:  ${OUT%.csv}.summary.txt"
cat "${OUT%.csv}.summary.txt"
