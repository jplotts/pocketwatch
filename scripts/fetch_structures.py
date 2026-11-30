#!/usr/bin/env python3
"""Fetch AlphaFold structures for the enzyme pool, and account for every drop.

Why the accounting matters more than the fetch: CLIPZyme's dataset swallows
per-sample failures. `enzyme_screening.py:244-247` wraps __getitem__ in
try/except, warns, and returns None, and ignore_None_collate then drops those
rows from the batch. An enzyme with no structure therefore vanishes with no
record, and any metric computed afterwards has an unknown denominator. This
stage makes the pool explicit: every requested accession appears in the
manifest with a status, so the eval can take its denominator from a file
rather than from whatever survived.

Storage: only CA atoms are kept, since protein_utils.filter_resolution keeps
exactly those for protein_resolution="residue". That is ~6 GB over the pool
rather than ~79 GB of full mmCIF, and the file stays valid mmCIF so upstream's
Bio.PDB.MMCIFParser reads it unmodified.

    python3 scripts/fetch_structures.py \
        --sequences /path/to/uniprot2sequence.p \
        --out-dir /path/to/structures \
        --manifest /path/to/structures/manifest.csv

Re-running skips accessions already on disk, so a job stopped at its walltime
resumes where it left off.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import random
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

# AlphaFold DB file naming. CLIPZyme's dataset hardcodes the v4 suffix at
# enzyme_screening.py:40; the version actually fetched is recorded per row in
# the manifest, so the two never have to be inferred from a filename.
AFDB_URL = "https://alphafold.ebi.ac.uk/files/AF-{acc}-F1-model_v{version}.cif"

# Generic client identifier: no user, host or project details leave the machine.
USER_AGENT = "pocketwatch/0.1 (+structure-fetch)"

STATUSES = (
    "ok",            # fetched, parsed, CA written
    "cached",        # already on disk from an earlier run
    "no_model",      # 404 — AFDB has no model for this accession; not retryable
    "fetch_error",   # timeout, 5xx, connection reset — retryable
    "parse_failed",  # downloaded but unreadable, or no CA atoms
)

# Statuses that remove an enzyme from the pool.
DROPPED = ("no_model", "fetch_error", "parse_failed")

# Shared with fetch_bulk.py: both stages write these columns, so their
# manifests describe one pool and can be read as one table.
MANIFEST_FIELDS = ["uniprot_id", "status", "model_version", "n_ca",
                   "seq_len", "seq_match", "error"]

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "ASX": "B", "GLX": "Z", "XLE": "J",
}


def afdb_url(acc: str, version: int) -> str:
    """The AFDB download URL for one accession."""
    return AFDB_URL.format(acc=acc, version=version)


def output_name(acc: str, version: int) -> str:
    """Filename for a stored structure, carrying its true model version."""
    return f"AF-{acc}-F1-model_v{version}.cif"


def classify_http_error(code: int) -> str:
    """Map an HTTP status to a manifest status.

    404 means AFDB has no model for the accession, which is permanent and must
    not be retried. Everything else is treated as transient.
    """
    return "no_model" if code == 404 else "fetch_error"


def is_retryable(code: int) -> bool:
    """Whether an HTTP status is worth another attempt.

    429 is the one that matters: AFDB's rate limit is CDN-enforced and
    undocumented, so being throttled is an expected part of a normal run
    rather than an error.
    """
    return code == 429 or 500 <= code < 600


def retry_after_seconds(value):
    """Parse a Retry-After header value, or None if it is unusable.

    Only the delta-seconds form is honoured. The spec also allows an HTTP
    date, but treating an unparseable value as "retry now" is the failure
    that got us rate-limited, so anything else falls back to the backoff.
    """
    try:
        secs = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return secs if secs >= 0 else None


def retry_delay(attempt, retry_after=None, base=2.0, cap=120.0, jitter=0.0):
    """Seconds to wait before retry number `attempt` (0-based).

    The server's own Retry-After wins when it sends one; otherwise the delay
    doubles per attempt. Jitter spreads the retries of workers that were
    throttled in the same instant, which would otherwise all come back
    together and be throttled again.
    """
    stated = retry_after_seconds(retry_after)
    delay = float(stated) if stated is not None else base * (2 ** attempt)
    delay = min(delay, cap)
    if jitter:
        delay += random.uniform(0.0, jitter * delay)
    return delay


def three_to_one(resnames) -> str:
    """Convert 3-letter residue names to a one-letter sequence.

    Unknown residues become 'X' rather than raising, so one odd residue cannot
    discard an otherwise usable structure.
    """
    return "".join(THREE_TO_ONE.get(str(r).upper(), "X") for r in resnames)


def ca_only_mmcif(src_path: str, dst_path: str, acc: str):
    """Rewrite an mmCIF keeping only CA atoms. Returns (n_ca, resnames).

    Imported lazily so the module's pure functions stay testable without
    Biopython installed.
    """
    import Bio.PDB
    from Bio.PDB.mmcifio import MMCIFIO

    structure = Bio.PDB.MMCIFParser(QUIET=True).get_structure(acc, src_path)

    resnames = []
    for model in structure:
        for chain in model:
            for residue in chain:
                if residue.id[0] != " ":  # skip HETATM, as upstream does
                    continue
                for atom in list(residue):
                    if atom.get_name() != "CA":
                        residue.detach_child(atom.get_id())
                if "CA" in residue:
                    resnames.append(residue.get_resname())

    if not resnames:
        raise ValueError("no CA atoms found")

    io = MMCIFIO()
    io.set_structure(structure)
    io.save(dst_path)
    return len(resnames), resnames


# Per-worker timestamp of the last request issued, used to pace this process.
_LAST_REQUEST = [0.0]


def _pace(min_interval):
    """Sleep until this worker is allowed to issue its next request."""
    if min_interval <= 0:
        return
    wait_for = _LAST_REQUEST[0] + min_interval - time.monotonic()
    if wait_for > 0:
        time.sleep(wait_for)
    _LAST_REQUEST[0] = time.monotonic()


def download_one(acc, version, timeout, retries=0, min_interval=0.0, sleeper=None):
    """Download one accession's mmCIF. Returns (body, status, error).

    `body` is None unless the status is 'ok'. Retries a throttled or failed
    request up to `retries` times, pacing every attempt, so a 429 costs a wait
    rather than the accession. `sleeper` is injected for tests.
    """
    sleep = sleeper if sleeper is not None else time.sleep
    req = urllib.request.Request(afdb_url(acc, version),
                                 headers={"User-Agent": USER_AGENT})
    status, error = "fetch_error", "no attempt made"
    for attempt in range(retries + 1):
        _pace(min_interval)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(), "ok", ""
        except urllib.error.HTTPError as exc:
            status, error = classify_http_error(exc.code), f"HTTP {exc.code}"
            if not is_retryable(exc.code):
                return None, status, error
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            status, error, retry_after = "fetch_error", str(exc)[:200], None
        if attempt < retries:
            sleep(retry_delay(attempt, retry_after, jitter=0.25))
    return None, status, f"{error} after {retries + 1} attempts"


def fetch_one(acc, sequence, out_dir, version, timeout,
              retries=0, min_interval=0.0, tmp_dir=None) -> dict:
    """Fetch and store one accession. Never raises; returns a manifest row.

    `sequence` is this accession's amino-acid string, or None to skip the
    structure/sequence comparison. Passed per call rather than as a lookup
    table so worker processes need no copy of the 89 MB mapping.
    """
    row = {
        "uniprot_id": acc,
        "status": "",
        "model_version": version,
        "n_ca": "",
        "seq_len": "",
        "seq_match": "",
        "error": "",
    }
    dst = os.path.join(out_dir, output_name(acc, version))

    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        row["status"] = "cached"
        return row

    body, status, error = download_one(acc, version, timeout, retries, min_interval)
    if status != "ok":
        row["status"] = status
        row["error"] = error
        return row

    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(dir=tmp_dir, suffix=".cif.part")
        with os.fdopen(fd, "wb") as fh:
            fh.write(body)
        n_ca, resnames = ca_only_mmcif(tmp, dst, acc)
        row["status"] = "ok"
        row["n_ca"] = n_ca
        if sequence:
            row["seq_len"] = len(sequence)
            # Compared because a structure/sequence mismatch is the silent
            # failure the whole project is most exposed to (see chunk 4.3).
            row["seq_match"] = int(three_to_one(resnames) == sequence)
    except Exception as exc:  # noqa: BLE001 - a bad file must not stop the run
        row["status"] = "parse_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        if os.path.exists(dst):
            os.unlink(dst)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    return row


# Worker plumbing. Processes, not threads: the per-structure cost is Biopython
# parsing, which is pure Python and so GIL-bound — threads would overlap the
# network waits and then serialise every parse. Measured difference for the
# full pool is roughly 14 hours against 2.
#
# The per-worker arguments are set once by the initializer rather than pickled
# with every task, and the task function is module-level so it is picklable at
# all (a lambda is not).
_WORKER = {}


def _init_worker(out_dir, version, timeout, retries, min_interval, tmp_dir):
    _WORKER.update(out_dir=out_dir, version=version, timeout=timeout,
                   retries=retries, min_interval=min_interval, tmp_dir=tmp_dir)


def _fetch_task(task) -> dict:
    acc, sequence = task
    return fetch_one(acc, sequence, **_WORKER)


def summarise(rows) -> dict:
    """Count rows by status, plus the pool and drop totals."""
    counts = {s: 0 for s in STATUSES}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    requested = sum(counts.values())
    dropped = sum(counts[s] for s in DROPPED)
    # Only a structure written during this run was compared against its
    # sequence; a 'cached' row carries no comparison, because re-checking it
    # would mean re-parsing the whole pool. Reporting the mismatch count
    # without its denominator would make a 0 look like a statement about the
    # pool when it is a statement about this run.
    compared = sum(1 for r in rows if r.get("seq_match") in (0, 1))
    mismatched = sum(1 for r in rows if r.get("seq_match") == 0)
    return {
        "requested": requested,
        "pool": counts["ok"] + counts["cached"],
        "dropped": dropped,
        "drop_fraction": (dropped / requested) if requested else 0.0,
        "seq_compared": compared,
        "seq_mismatched": mismatched,
        **counts,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", required=True,
                    help="uniprot2sequence.p; supplies the accession list and "
                         "the sequences the structures are checked against")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True,
                    help="CSV written row by row, so a killed job keeps its record")
    ap.add_argument("--ids", help="optional newline-delimited subset of accessions")
    ap.add_argument("--version", type=int, default=6,
                    help="AFDB model version (default 6; CLIPZyme's documented v4 is gone)")
    ap.add_argument("--workers", type=int, default=8,
                    help="worker processes; match --cpus-per-task, and keep modest "
                         "since each one also opens requests to someone else's server")
    ap.add_argument("--chunksize", type=int, default=32,
                    help="accessions dispatched per worker handoff; too small and "
                         "IPC overhead dominates a sub-second task")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--tmp-dir",
                    help="where to put the downloaded intermediate; default is the "
                         "system temp directory, which on a compute node is local "
                         "disk. Never point this at shared storage.")
    ap.add_argument("--rate", type=float, default=3.0,
                    help="requests per second across all workers. AFDB's limit is "
                         "CDN-enforced and unpublished; an unpaced run was cut off "
                         "with HTTP 429 after ~5,700 requests, so this is set low "
                         "on purpose (default 3/s)")
    ap.add_argument("--retries", type=int, default=5,
                    help="retries per accession, honouring Retry-After and otherwise "
                         "doubling the delay. Being throttled should cost a wait, "
                         "not the structure")
    ap.add_argument("--limit", type=int, help="stop after N accessions (for a trial run)")
    ap.add_argument("--max-drop-frac", type=float, default=0.05,
                    help="exit non-zero if more than this fraction is dropped, so a "
                         "large silent loss cannot become a published number")
    args = ap.parse_args(argv)

    with open(args.sequences, "rb") as fh:
        sequences = pickle.load(fh)

    accs = sorted(sequences)
    if args.ids:
        with open(args.ids) as fh:
            wanted = {line.strip() for line in fh if line.strip()}
        accs = [a for a in accs if a in wanted]
    if args.limit:
        accs = accs[: args.limit]

    os.makedirs(args.out_dir, exist_ok=True)

    # Pacing is per worker, so each one waits long enough that the workers
    # together stay under --rate however many there are.
    min_interval = (args.workers / args.rate) if args.rate > 0 else 0.0

    print(f"accessions : {len(accs):,}")
    print(f"out-dir    : {args.out_dir}")
    print(f"version    : v{args.version}")
    print(f"workers    : {args.workers}")
    print(f"rate       : {args.rate:g}/s overall "
          f"({min_interval:.2f}s between requests per worker)")
    print(f"retries    : {args.retries}")
    if args.rate > 0:
        print(f"floor      : {len(accs) / args.rate / 60:.0f} min at that rate, "
              f"before retries")
    sys.stdout.flush()

    rows = []
    with open(args.manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.out_dir, args.version, args.timeout,
                      args.retries, min_interval, args.tmp_dir),
        ) as pool:
            tasks = ((acc, sequences.get(acc)) for acc in accs)
            for i, row in enumerate(
                pool.map(_fetch_task, tasks, chunksize=args.chunksize),
                start=1,
            ):
                writer.writerow(row)
                rows.append(row)
                if i % 1000 == 0:
                    fh.flush()
                    print(f"  {i:,}/{len(accs):,}", flush=True)

    s = summarise(rows)
    print("=" * 62)
    print(f"requested      : {s['requested']:,}")
    print(f"pool           : {s['pool']:,}  (ok {s['ok']:,}, cached {s['cached']:,})")
    print(f"no_model       : {s['no_model']:,}   (404 — AFDB has no model)")
    print(f"fetch_error    : {s['fetch_error']:,}   (retryable: rerun to pick these up)")
    print(f"parse_failed   : {s['parse_failed']:,}")
    print(f"seq compared   : {s['seq_compared']:,}   (only structures written this run)")
    print(f"seq mismatched : {s['seq_mismatched']:,}   (of those compared, structure != sequence)")
    print(f"dropped        : {s['dropped']:,} ({100 * s['drop_fraction']:.2f}%)")
    print(f"finished       : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print("=" * 62)

    if s["drop_fraction"] > args.max_drop_frac:
        print(f"FAILED: drop fraction {s['drop_fraction']:.3f} exceeds "
              f"--max-drop-frac {args.max_drop_frac}", file=sys.stderr)
        return 1
    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
