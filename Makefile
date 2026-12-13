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
DATA_DIR         ?= $(USER_SPACE)/pocketwatch-data
STRUCTURES_DIR   ?= $(DATA_DIR)/structures
# The Swiss-Prot archive: 37 GB, and deletable once the parse has run.
BULK_TAR         ?= $(DATA_DIR)/swissprot_cif_v6.tar
# EnzymeCAGE's shipped pockets, which define modes B, C and D.
POCKET_INFO      ?= $(DATA_DIR)/dataset/RHEA/2025-02-05/pockets/pocket_info.csv

# --- Scheduler ----------------------------------------------------------
# Partition and GPU feature names are site-specific. Leave GPU_CONSTRAINT
# empty to let the scheduler pick any available card.
CPU_PARTITION   ?= batch
# Query enzymes for the mode comparison. 2000 already gives a CI of +/-0.01.
QUERIES         ?= 2000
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

# --- Job submission -----------------------------------------------------
# sbatch --parsable prints the job id on its own (id;cluster on a federated
# site, hence the strip), so the log paths below can be filled in instead of
# printed as a <jobid> placeholder to be substituted by hand.
#
#   $(1) environment assignments   $(2) extra sbatch options
#   $(3) the script                $(4) its #SBATCH --job-name
define submit
	@jobid=$$(ssh $(SSH_HOST) 'cd $(REMOTE) && mkdir -p logs && \
	  $(1) sbatch --parsable $(2) $(3)'); \
	jobid=$${jobid%%;*}; \
	if [ -z "$$jobid" ]; then echo "ERROR: sbatch returned no job id" >&2; exit 1; fi; \
	echo "submitted:  $(4) as job $$jobid"; \
	echo; \
	echo "Watch it:   ssh $(SSH_HOST) 'squeue -j $$jobid'"; \
	echo "Read it:    ssh $(SSH_HOST) 'tail -30 $(REMOTE)/logs/$(4)-$$jobid.out'"; \
	echo "Errors:     ssh $(SSH_HOST) 'tail -30 $(REMOTE)/logs/$(4)-$$jobid.err'"; \
	echo
endef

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
	@# .git is included deliberately. CLIPZyme's scripts/main.py resolves the
	@# repository containing its working directory and raises without one, so
	@# syncing it (304 KB) costs less than the code needed to work around its
	@# absence.
	rsync -azP --exclude-from=.gitignore \
	  ./ $(SSH_HOST):$(REMOTE)/

.PHONY: build-remote
build-remote: check-config  ## Submit the image build job and print how to watch it
	@# logs/ is gitignored, and Slurm opens --output at launch, so it must
	@# exist before sbatch runs.
	$(call submit,SIF=$(SIF) APPTAINER_CACHE=$(APPTAINER_CACHE),--partition=$(CPU_PARTITION),scripts/build_image.sbatch,pw-build)
	@echo "Takes 10-25 min: ~2 GB of torch wheels plus 26 more packages. The"
	@echo "definition's last step imports clipzyme, so a bad pin fails the job."

# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

.PHONY: verify-remote
verify-remote: check-config  ## Submit the GPU verification job and print how to watch it
	@# logs/ is gitignored, and Slurm opens --output at launch, so it must
	@# exist before sbatch runs.
	$(call submit,,$(SBATCH_OPTS),scripts/verify_env.sbatch,pw-verify)
	@echo "If submission times out over SSH, check squeue before retrying —"
	@echo "the job is usually queued regardless."

.PHONY: download-remote
download-remote: check-config  ## Submit the Swiss-Prot archive download (stage 1 of 2)
	$(call submit,BULK_TAR=$(BULK_TAR),--partition=$(CPU_PARTITION),scripts/download_bulk.sbatch,pw-dl)
	@echo "Archive:    $(BULK_TAR)  (37 GB)"
	@echo
	@echo "Resumable at the byte: if it times out, submit it again."

.PHONY: bulk-remote
bulk-remote: check-config  ## Filter the downloaded archive (stage 2 of 2)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) BULK_TAR=$(BULK_TAR),--partition=$(CPU_PARTITION),scripts/fetch_bulk.sbatch,pw-bulk)
	@echo "Manifest:   $(STRUCTURES_DIR)/manifest-bulk.csv"
	@echo "Remainder:  $(STRUCTURES_DIR)/remaining.txt  (feeds fetch-remote)"
	@echo
	@echo "Needs download-remote to have finished. Structures already written"
	@echo "are not re-parsed, so a timeout is resumed by submitting again."
	@echo "Accessions the archive lacks are TrEMBL, and go through fetch-remote."

.PHONY: fetch-remote
fetch-remote: check-config  ## Fetch the accessions the archive lacked (stage 3 of 3)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR),--partition=$(CPU_PARTITION),scripts/fetch_structures.sbatch,pw-fetch)
	@echo "Manifest:   $(STRUCTURES_DIR)/manifest.csv  (one row per accession)"
	@echo
	@echo "Paced at 3 requests/second on purpose: AFDB throttles, and an unpaced"
	@echo "run lost 256,004 accessions to HTTP 429. Expect roughly 80 minutes."
	@echo "Resumable: a rerun skips what is already on disk."

.PHONY: prep-remote
prep-remote: check-config  ## Build the index pickles and v4 symlinks
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) POCKET_INFO=$(POCKET_INFO),--partition=$(CPU_PARTITION),scripts/prepare_eval.sbatch,pw-prep)
	@echo "Idempotent: re-run it after the structure set changes."
	@echo "Writes both index sets: the full pool and the pocket pool."

.PHONY: eval-a-smoke
eval-a-smoke: check-config  ## Same job over ~200 enzymes, to shake out the paths
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) DATASETS_DIR=$(DATA_DIR)/datasets-smoke PW_RESULTS=$(DATA_DIR)/results/mode-a-smoke,$(SBATCH_OPTS) --job-name=pw-eval-a --time=0-01:00:00,scripts/eval_mode.sbatch,pw-eval-a)
	@echo "Identical to eval-a except for the index set bound at /home/datasets,"
	@echo "so it exercises the checkpoint load, the graph build and every path."

.PHONY: eval-a
eval-a: check-config  ## Encode the pool with the published checkpoint (mode A)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR),$(SBATCH_OPTS) --job-name=pw-eval-a,scripts/eval_mode.sbatch,pw-eval-a)
	@echo "Needs prep-remote, and eval-a-smoke to have passed first."

.PHONY: eval-b-smoke
eval-b-smoke: check-config  ## Mode B over ~200 pocket enzymes, to shake out the paths
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) CONFIG=configs/eval_mode_b.json DATASETS_DIR=$(DATA_DIR)/datasets-pocket-smoke PW_RESULTS=$(DATA_DIR)/results/mode-b-smoke,$(SBATCH_OPTS) --job-name=pw-eval-b --time=0-01:00:00,scripts/eval_mode.sbatch,pw-eval-b)
	@echo "Same script and same checkpoint as mode A. Only the config and the"
	@echo "index set differ, which is what keeps the modes comparable."

.PHONY: eval-b
eval-b: check-config  ## Encode the pocket pool, pocket residues only (mode B)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) CONFIG=configs/eval_mode_b.json DATASETS_DIR=$(DATA_DIR)/datasets-pocket PW_RESULTS=$(DATA_DIR)/results/mode-b,$(SBATCH_OPTS) --job-name=pw-eval-b,scripts/eval_mode.sbatch,pw-eval-b)
	@echo "Needs prep-remote, and eval-b-smoke to have passed first."

.PHONY: eval-c
eval-c: check-config  ## Encode the pocket plus an 8 A context shell (mode C)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) CONFIG=configs/eval_mode_c.json DATASETS_DIR=$(DATA_DIR)/datasets-pocket PW_RESULTS=$(DATA_DIR)/results/mode-c,$(SBATCH_OPTS) --job-name=pw-eval-c,scripts/eval_mode.sbatch,pw-eval-c)
	@echo "Same pool as mode B. Median 104 residues against the pocket's 33."

.PHONY: eval-d
eval-d: check-config  ## Encode a size-matched random patch elsewhere (mode D)
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) STRUCTURES_DIR=$(STRUCTURES_DIR) CONFIG=configs/eval_mode_d.json DATASETS_DIR=$(DATA_DIR)/datasets-pocket PW_RESULTS=$(DATA_DIR)/results/mode-d,$(SBATCH_OPTS) --job-name=pw-eval-d,scripts/eval_mode.sbatch,pw-eval-d)
	@echo "The control for mode B: same residue count, wrong place."

.PHONY: compare-remote
compare-remote: check-config  ## Score every mode that has results against the others
	$(call submit,SIF=$(SIF) DATA_DIR=$(DATA_DIR) QUERIES=$(QUERIES),--partition=$(CPU_PARTITION),scripts/compare_modes.sbatch,pw-compare)
	@echo "Includes only the modes with hiddens on disk. Mode A is the baseline."

.PHONY: eval-a-argv
eval-a-argv: check-config  ## Print the arguments eval-a would pass, running nothing
	ssh $(SSH_HOST) 'cd $(REMOTE) && \
	  PW_DATA=$(DATA_DIR) PW_RESULTS=$(DATA_DIR)/results/mode-a \
	  PW_GRAPHS=$(DATA_DIR)/graphs \
	  PW_STRUCTURES_V4=$(DATA_DIR)/structures-v4-links PW_WORKERS=8 \
	  singularity exec --bind $(DATA_DIR):$(DATA_DIR) $(SIF) \
	  python3 scripts/run_eval.py --config configs/eval_mode_a.json --print-argv'

.PHONY: test
test:  ## Run the unit tests (no GPU, no cluster)
	python3 -m unittest discover -s tests -t . -v

.PHONY: lint
lint:  ## Syntax-check the scripts without running them
	python3 -m py_compile scripts/verify_env.py
	bash -n scripts/verify_env.sbatch
	bash -n scripts/build_image.sbatch
	bash -n scripts/fetch_structures.sbatch
	bash -n scripts/fetch_bulk.sbatch
	bash -n scripts/download_bulk.sbatch
	bash -n scripts/prepare_eval.sbatch
	bash -n scripts/eval_mode.sbatch
	bash -n scripts/compare_modes.sbatch
	python3 -m py_compile scripts/make_indexes.py
	python3 -m py_compile scripts/make_pockets.py
	python3 -m py_compile scripts/link_v4_names.py
	python3 -m py_compile scripts/run_eval.py
	python3 -m py_compile scripts/compare_mode_a.py
	python3 -m py_compile scripts/compare_modes.py
	python3 -m py_compile pocketwatch/datasets.py
	python3 -c "import json; json.load(open('configs/eval_mode_a.json'))"
	python3 -c "import json; json.load(open('configs/eval_mode_b.json'))"
	python3 -c "import json; json.load(open('configs/eval_mode_c.json'))"
	python3 -c "import json; json.load(open('configs/eval_mode_d.json'))"
	python3 -m py_compile scripts/fetch_structures.py
	python3 -m py_compile scripts/fetch_bulk.py
	@echo "ok"

.PHONY: check
check: lint test  ## Everything testable without the cluster
