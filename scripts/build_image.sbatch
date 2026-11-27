#!/bin/bash -l
#SBATCH --job-name=pw-build
#SBATCH --partition=batch
#SBATCH --time=0-01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Build the .sif on a compute node.
#
# The directives above are deliberate:
#   --mem=48G   a node's /tmp is often memory and counts against --mem; an
#               image unpack that exceeds it is OOM-killed mid-build
#   batch       a build needs no GPU, so it must not sit in the gpu queue
#
# Submit from the repository root on the cluster. `logs/` must already exist;
# Slurm opens --output at launch and fails if it does not. `make build-remote`
# creates it and sets APPTAINER_CACHE.
#
#   sbatch scripts/build_image.sbatch

set -euo pipefail

SIF="${SIF:-pocketwatch-base.sif}"
DEF="${DEF:-apptainer/base.def}"
APPTAINER_CACHE="${APPTAINER_CACHE:-$HOME/.apptainer-cache}"

# Keep the cache off home, which is usually small, and the unpack directory on
# node-local /tmp — some scratch filesystems reject filenames containing a
# colon and so cannot hold an unpacked container root filesystem.
export APPTAINER_CACHEDIR="${APPTAINER_CACHE}"
export APPTAINER_TMPDIR="/tmp/pw-build-${SLURM_JOB_ID:-$$}"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"
trap 'rm -rf "${APPTAINER_TMPDIR}"' EXIT

echo "=== job ${SLURM_JOB_ID:-?} on $(hostname) ==="
echo "started:  $(date -Is)"
echo "def:      ${DEF}"
echo "sif:      ${SIF}"
echo "cachedir: ${APPTAINER_CACHEDIR}"
echo "tmpdir:   ${APPTAINER_TMPDIR}"

if [[ ! -f "${DEF}" ]]; then
    echo "ERROR: ${DEF} not found. Submit from the repository root." >&2
    exit 2
fi

# /usr/bin/apptainer, not `module load apptainer`: a site-configured bind path
# has no mount point inside a half-built image, so module builds fail with
# `destination <path> doesn't exist in container`.
#
# --force overwrites an existing .sif rather than prompting, since a batch job
# has no terminal to answer on.
/usr/bin/apptainer build --force "${SIF}" "${DEF}"

echo "finished: $(date -Is)"
ls -lh "${SIF}"
