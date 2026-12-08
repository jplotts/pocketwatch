#!/usr/bin/env python3
"""Run one CLIPZyme eval config, with our dataset registered.

Why a runner instead of `scripts/dispatcher.py`: the dispatcher exists to fan a
hyperparameter grid across several GPUs, which under Slurm we neither have nor
want -- the allocation is one GPU and the grid is one point. It also launches
`scripts/main.py` as a subprocess, and our dataset subclass has to be imported
into that process before the registry is consulted.

What this does not do is reimplement any of it. The config is turned into flags
by CLIPZyme's own `parse_dispatcher_config`, so the arguments main.py sees are
byte-for-byte what the dispatcher would have passed, and `--results_path` and
`--experiment_name` are derived the same way the dispatcher derives them.

Paths in the config are written as ${PW_*} so the config itself stays free of
any site's layout. They are expanded here from the environment, and an unset
one is an error rather than a directory literally named "${PW_DATA}".

The working directory is left alone: `main.py:70` resolves the repository
containing it, which works because `make sync` includes `.git`.

    python3 scripts/run_eval.py --config configs/eval_mode_a.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import sys

CLIPZYME_DIR = os.environ.get("CLIPZYME_DIR", "/opt/clipzyme")


def expand(obj):
    """Expand ${VAR} through a loaded config, leaving non-strings alone."""
    if isinstance(obj, str):
        out = os.path.expandvars(obj)
        if "${" in out:
            missing = out[out.index("${"):].split("}")[0] + "}"
            raise SystemExit(f"unset environment variable in config: {missing}")
        return out
    if isinstance(obj, list):
        return [expand(v) for v in obj]
    if isinstance(obj, dict):
        return {k: expand(v) for k, v in obj.items()}
    return obj


def load_upstream_main(clipzyme_dir):
    """Import the pinned scripts/main.py by path; it is a script, not a module."""
    path = os.path.join(clipzyme_dir, "scripts", "main.py")
    if not os.path.exists(path):
        raise SystemExit(f"not found: {path} (set CLIPZYME_DIR)")
    spec = importlib.util.spec_from_file_location("clipzyme_main", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_argv(config, results_dir):
    """Turn a dispatcher config into main.py's argv, as the dispatcher would."""
    from clipzyme.utils.parsing import parse_dispatcher_config
    from clipzyme.utils.registry import md5

    experiments, _flags, _axies = parse_dispatcher_config(config)
    if len(experiments) != 1:
        raise SystemExit(
            f"config expands to {len(experiments)} runs; this runner takes one. "
            "Give each hyperparameter a single-element list.")

    flag_string = experiments[0]
    name = md5(flag_string)
    stem = os.path.join(results_dir, name)
    return shlex.split(flag_string) + [
        "--results_path", stem,
        "--experiment_name", name,
    ], name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results-dir", default=os.environ.get("PW_RESULTS", "."),
                    help="where the run's args and logs are written")
    ap.add_argument("--clipzyme-dir", default=CLIPZYME_DIR)
    ap.add_argument("--print-argv", action="store_true",
                    help="show the arguments and exit, running nothing")
    args = ap.parse_args(argv)

    with open(args.config) as fh:
        config = expand(json.load(fh))

    # Registers our dataset. Importing it pulls in clipzyme, whose __init__
    # registers everything upstream, so ours lands alongside rather than
    # instead of them.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import pocketwatch.datasets  # noqa: F401

    os.makedirs(args.results_dir, exist_ok=True)
    child_argv, name = build_argv(config, args.results_dir)

    if args.print_argv:
        print(f"experiment: {name}")
        print(" ".join(child_argv))
        return 0

    upstream = load_upstream_main(args.clipzyme_dir)

    sys.argv = ["main.py"] + child_argv
    run_args = upstream.parse_args()
    model, logger = upstream.train(run_args)

    # Mirrors the pinned __main__ block. For this config the inference happens
    # inside train() via eval_on_train_multigpu, so none of these fire; the
    # branch is kept so a config that does set them behaves as published.
    if run_args.dev or run_args.test or run_args.eval_on_train:
        if run_args.strategy == "ddp":
            import torch
            torch.distributed.destroy_process_group()
        if run_args.global_rank == 0:
            upstream.eval(model, logger, run_args)

    print(f"RESULT: PASSED ({name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
