#!/usr/bin/env python3
"""Prove the container runs correctly on the target machine.

Checks four things and exits non-zero if any required one fails, so a Slurm job
reports FAILED rather than quietly succeeding with a broken environment.

    1. Architecture is x86_64.  The cluster is x86; an image built anywhere
       else, or for the wrong platform, cannot run there.  This is the failure
       this script exists to catch.
    2. A GPU is visible to the container.  Requires `--nv` on the singularity
       command; without it the container sees no GPU and fails confusingly.
    3. torch is installed and reports the CUDA version it was built against.
    4. torch can actually reach the GPU.

Run with --cpu-ok to skip checks 2 and 4, which is how the unit tests exercise
this module off the cluster.  It relaxes the GPU checks only: a wrong
architecture still fails, since that is the trap worth catching early.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone

EXPECTED_ARCH = "x86_64"


def check_architecture(machine: str) -> str | None:
    """Return an error message if `machine` is not the architecture we need.

    Kept pure so it can be tested without a container or a cluster.
    """
    if machine == EXPECTED_ARCH:
        return None
    return (
        f"architecture is {machine}, not {EXPECTED_ARCH} — this image was built "
        "for the wrong platform and cannot run on the cluster"
    )


def _run(cmd: list[str]) -> str | None:
    """Run a command, returning stripped stdout, or None if it is unavailable."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu-ok", action="store_true",
                    help="do not fail when no GPU is present (local image testing)")
    ap.add_argument("--json", metavar="PATH",
                    help="also write the collected facts here as JSON")
    args = ap.parse_args(argv)

    facts: dict[str, object] = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    failures: list[str] = []

    print("=" * 62)
    print("PocketWatch 0.1 — environment verification")
    print("=" * 62)

    # Architecture: the whole reason this script exists.
    arch = str(facts["machine"])
    arch_error = check_architecture(arch)
    print(f"[{'FAIL' if arch_error else 'PASS'}] architecture   : "
          f"{arch} (want {EXPECTED_ARCH})")
    if arch_error:
        failures.append(arch_error)

    print(f"[INFO] hostname       : {facts['hostname']}")
    print(f"[INFO] python         : {facts['python']}")

    # Does the host expose a GPU to us?
    smi = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader"])
    facts["nvidia_smi"] = smi
    if smi:
        print(f"[PASS] nvidia-smi     : {smi}")
    else:
        print("[{}] nvidia-smi     : not available"
              .format("WARN" if args.cpu_ok else "FAIL"))
        if not args.cpu_ok:
            failures.append(
                "nvidia-smi found no GPU — either the job did not request one "
                "(--gres=gpu:1) or singularity was run without --nv"
            )

    # torch, and whether it can reach the GPU.
    try:
        import torch
    except ImportError as exc:
        facts["torch"] = None
        print(f"[FAIL] torch          : not importable ({exc})")
        failures.append("torch is not installed in the image")
    else:
        facts["torch"] = torch.__version__
        facts["torch_cuda_build"] = torch.version.cuda
        print(f"[PASS] torch          : {torch.__version__} "
              f"(built against CUDA {torch.version.cuda})")

        available = torch.cuda.is_available()
        facts["cuda_available"] = available
        if available:
            names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            facts["cuda_devices"] = names
            print(f"[PASS] torch.cuda     : {torch.cuda.device_count()} device(s): "
                  f"{', '.join(names)}")
            # A real allocation, not just a capability flag.
            try:
                x = torch.randn(1024, 1024, device="cuda")
                _ = (x @ x).sum().item()
                torch.cuda.synchronize()
                print("[PASS] gpu matmul     : succeeded")
                facts["gpu_matmul"] = True
            except Exception as exc:  # noqa: BLE001 - report whatever the driver says
                print(f"[FAIL] gpu matmul     : {exc}")
                facts["gpu_matmul"] = False
                failures.append(f"a GPU allocation failed: {exc}")
        else:
            print("[{}] torch.cuda     : no CUDA device visible"
                  .format("WARN" if args.cpu_ok else "FAIL"))
            if not args.cpu_ok:
                failures.append("torch.cuda.is_available() is False")

    if args.json:
        facts["failures"] = failures
        with open(args.json, "w") as fh:
            json.dump(facts, fh, indent=2, sort_keys=True)
        print(f"[INFO] wrote          : {args.json}")

    print("=" * 62)
    if failures:
        print(f"RESULT: FAILED ({len(failures)} problem(s))")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("RESULT: PASSED — gate 0 environment checks are green")
    return 0


if __name__ == "__main__":
    sys.exit(main())
