# PocketWatch

**Less protein, or the right protein?**
*Ablating representation scope in enzyme specificity prediction*

Models that predict which chemical reactions an enzyme will catalyse disagree
about how much of the enzyme is relevant. Some use the entire protein while
others pass only the pocket where the chemical binds. This repository tests
which representation is better.

The experiment holds the model fixed (CLIPZyme, used as published) and varies
only in which residues the enzyme encoder is allowed to see.

| Mode | Residues kept |
| --- | --- |
| **A** | all of them (stock CLIPZyme) |
| **B** | the active-site pocket only |
| **C** | pocket plus nearby context |
| **D** | a random set of the same size as B — the control |

Mode D is the control that checks if pocket location vs size is the
differentiator. That is, if we discover that B/C outperforms A, is it because
the of the specificity of the pocket residues, or is it merely because the 
model performs better with less data?

## Quick start

All GPU work runs on an HPC cluster using Slurm, Singularity or Apptainer, and
an NVIDIA GPU. Everything is configuable in `config.mk`, which is gitignored.

```bash
cp config.mk.example config.mk   # set your cluster user, SSH host and paths
make help
```

**Download AlphaFold data**

```bash
make sync           # rsync the repo to the cluster
make fetch-remote   # download a tar containing bulk dump of the data
make bulk-remote    # parse and keep just the data we're interested in
make fetch-remote   # fetch anything that may have been missing from the tar
```

**Build on the cluster.** 

```bash
make sync           # rsync the repo to the cluster
make build-remote   # prints the interactive-job build commands
make verify-remote  # submit the GPU check
```

## The environment check

`scripts/verify_env.py` verifies the cluster environment. It checks the
following things and exits non-zero if any fails. This prevents a broken
environment from failing silently:

1. Architecture is `x86_64`
2. A GPU is visible
3. `torch` can be imported
4. A real GPU allocation succeeds

## Layout

```
apptainer/base.def        the one image definition
scripts/verify_env.py     the four checks
scripts/verify_env.sbatch the Slurm job that runs them on a GPU node
Makefile                  the only entry point you need
```

## Licence

Apache-2.0. Some datasets this project consumes are less permissive —
EnzymeCAGE's data is CC BY-NC 4.0 — and none are redistributed here.
