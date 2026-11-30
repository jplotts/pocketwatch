#!/bin/bash -l
#SBATCH --job-name=pw-dl
#SBATCH --partition=batch
#SBATCH --time=0-08:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Download the AlphaFold Swiss-Prot mmCIF archive (plan item 1.7, stage 1 of 2).
#
# Split out from the parse because the two have nothing in common and fail
# differently: this job is one long transfer with no CPU cost, and the parse is
# CPU-bound with no network. Combining them is what put the first attempt over
# its 8 hour limit with no way to resume -- a stream has no restart point,
# whereas this job resumes at the byte it stopped on.
#
# Resubmit after a timeout and curl -C - continues the partial file. Nothing
# else need be done.
#
# Required environment (make download-remote sets these):
#   BULK_TAR  where the archive is written
#
#   sbatch scripts/download_bulk.sbatch

set -euo pipefail

BULK_TAR="${BULK_TAR:?set BULK_TAR to the archive path}"
AFDB_VERSION="${AFDB_VERSION:-6}"
URL="https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/swissprot_cif_v${AFDB_VERSION}.tar"

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "url:      ${URL}"
echo "out:      ${BULK_TAR}"

mkdir -p "$(dirname "${BULK_TAR}")"

# The expected size comes from the server rather than being hardcoded, so a
# new AFDB release cannot leave us comparing against a stale number.
REMOTE_BYTES="$(curl -sIL -A "pocketwatch/0.1 (+structure-fetch)" "${URL}" \
    | awk 'BEGIN{IGNORECASE=1} /^content-length:/ {n=$2} END {print n+0}' | tr -d '\r')"
echo "expected: ${REMOTE_BYTES} bytes"

if [ "${REMOTE_BYTES}" -le 0 ]; then
    echo "FAILED: server did not report a content length" >&2
    exit 1
fi

LOCAL_BYTES=0
if [ -f "${BULK_TAR}" ]; then
    LOCAL_BYTES="$(stat -c %s "${BULK_TAR}")"
    echo "on disk:  ${LOCAL_BYTES} bytes"
fi

if [ "${LOCAL_BYTES}" -eq "${REMOTE_BYTES}" ]; then
    echo "already complete; nothing to do"
else
    # -C - resumes a partial file; --retry rides out a dropped connection
    # without losing the bytes already on disk.
    curl -L -C - \
        -A "pocketwatch/0.1 (+structure-fetch)" \
        --retry 10 --retry-delay 15 --retry-all-errors \
        --speed-time 300 --speed-limit 10240 \
        -o "${BULK_TAR}" "${URL}"
    LOCAL_BYTES="$(stat -c %s "${BULK_TAR}")"
fi

echo "final:    ${LOCAL_BYTES} bytes"
if [ "${LOCAL_BYTES}" -ne "${REMOTE_BYTES}" ]; then
    echo "FAILED: ${LOCAL_BYTES} of ${REMOTE_BYTES} bytes; resubmit to resume" >&2
    exit 1
fi

# A truncated tar reads fine for a long way and then throws, so the archive is
# checked end to end here rather than halfway through the parse job.
echo "verifying archive..."
tar -tf "${BULK_TAR}" | tail -1
echo "RESULT: PASSED"
echo "finished: $(date -Is)"
