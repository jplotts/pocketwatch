# PocketWatch build and verification entry point.
#
# Everything below is overridable:  make verify-remote CLUSTER_USER=jsmith
# or copy config.mk.example to config.mk and edit as needed.
#
-include config.mk

# --- Where things live on the cluster -----------------------------------
# Set CLUSTER_USER and USER_SPACE in config.mk
CLUSTER_USER     ?= your_user
USER_SPACE       ?= /path/to/your/cluster/space
REMOTE           ?= $(USER_SPACE)/pocketwatch
APPTAINER_CACHE  ?= $(USER_SPACE)/.apptainer-cache

# --- Scheduler ----------------------------------------------------------
# Partition and GPU feature names are site-specific. Leave GPU_CONSTRAINT
# empty to let the scheduler pick any available card.
CPU_PARTITION   ?= batch
GPU_PARTITION   ?= gpu
GPU_CONSTRAINT  ?=
SBATCH_OPTS     ?= --partition=$(GPU_PARTITION) \
                   $(if $(GPU_CONSTRAINT),--constraint="$(GPU_CONSTRAINT)",)

# --- Local --------------------------------------------------------------
SSH_HOST  ?= your_host
SIF       ?= pocketwatch-base.sif

.DEFAULT_GOAL := help

.PHONY: help
help:  ## Show this help
	@echo "PocketWatch"
	@echo
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Build and verify (everything runs on the cluster):"
	@echo "    make sync && make build-remote && make verify-remote"
	@echo
	@echo "Current configuration (edit config.mk to change):"
	@echo "    CLUSTER_USER    = $(CLUSTER_USER)"
	@echo "    SSH_HOST        = $(SSH_HOST)"
	@echo "    USER_SPACE      = $(USER_SPACE)"
	@echo "    REMOTE          = $(REMOTE)"
	@echo "    APPTAINER_CACHE = $(APPTAINER_CACHE)"
	@echo "    GPU_PARTITION   = $(GPU_PARTITION)"
	@echo "    GPU_CONSTRAINT  = $(GPU_CONSTRAINT)"

# --------------------------------------------------------------------------
# Build on the cluster
# --------------------------------------------------------------------------

.PHONY: check-config
check-config:  ## Fail early if the cluster location is still a placeholder
	@fail=0; \
	case "$(USER_SPACE)" in /path/to/*) \
	  echo "ERROR: USER_SPACE is still $(USER_SPACE)"; fail=1 ;; esac; \
	case "$(SSH_HOST)" in your_host) \
	  echo "ERROR: SSH_HOST is still your_host"; fail=1 ;; esac; \
	if [ $$fail -ne 0 ]; then \
	  echo "       Set them in config.mk (see config.mk.example)."; exit 1; fi
	@echo "config ok: $(SSH_HOST):$(REMOTE)"

.PHONY: sync
sync: check-config  ## Copy the repo (not data, not .sif) to the cluster
	rsync -azP --exclude-from=.gitignore --exclude='.git' \
	  ./ $(SSH_HOST):$(REMOTE)/

.PHONY: build-remote
build-remote: check-config  ## Submit the image build job and print how to watch it
	@# logs/ is gitignored, and Slurm opens --output at launch, so it must
	@# exist before sbatch runs.
	ssh $(SSH_HOST) 'cd $(REMOTE) && mkdir -p logs && \
	  SIF=$(SIF) APPTAINER_CACHE=$(APPTAINER_CACHE) \
	  sbatch --partition=$(CPU_PARTITION) scripts/build_image.sbatch'
	@echo
	@echo "Watch it:   ssh $(SSH_HOST) 'squeue -u \$$USER'"
	@echo "Read it:    ssh $(SSH_HOST) 'tail -f $(REMOTE)/logs/pw-build-<jobid>.out'"
	@echo
	@echo "Takes 10-25 min: ~2 GB of torch wheels plus 26 more packages. The"
	@echo "definition's last step imports clipzyme, so a bad pin fails the job."

# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

.PHONY: verify-remote
verify-remote: check-config  ## Submit the GPU verification job and print how to watch it
	@# logs/ is gitignored, and Slurm opens --output at launch, so it must
	@# exist before sbatch runs.
	ssh $(SSH_HOST) 'cd $(REMOTE) && mkdir -p logs && sbatch $(SBATCH_OPTS) scripts/verify_env.sbatch'
	@echo
	@echo "Watch it:   ssh $(SSH_HOST) 'squeue -u \$$USER'"
	@echo "Read it:    ssh $(SSH_HOST) 'cat $(REMOTE)/logs/pw-verify-<jobid>.out'"
	@echo
	@echo "If submission times out over SSH, check squeue before retrying —"
	@echo "the job is usually queued regardless."

.PHONY: test
test:  ## Run the unit tests (no GPU, no cluster)
	python3 -m unittest discover -s tests -t . -v

.PHONY: lint
lint:  ## Syntax-check the scripts without running them
	python3 -m py_compile scripts/verify_env.py
	bash -n scripts/verify_env.sbatch
	bash -n scripts/build_image.sbatch
	@echo "ok"

.PHONY: check
check: lint test  ## Everything testable without the cluster
