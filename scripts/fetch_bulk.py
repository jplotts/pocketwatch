#!/usr/bin/env python3
"""Fill the structure pool from AlphaFold's Swiss-Prot bulk tar (plan item 1.7).

Why this exists: fetching one file per accession does not work at our volume.
A run over the 261,907-accession pool got 5,694 structures through and then
took HTTP 429 on the remaining 256,004 -- AFDB's rate limit is CDN-enforced
and undocumented, so there is no number to tune toward. This stage makes a
single request to a different host instead:

    https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/swissprot_cif_v6.tar

Why the tar is streamed rather than downloaded: it is 37 GB, and the gzipped
mmCIF inside it is roughly 39 GB extracted. Together that is most of a 100 GB
scratch quota, which also has to hold the output. But tar is a sequential
format, so tarfile can read it straight off the socket (mode="r|") and nothing
but the ~25 KB CA-only result ever reaches disk.

Accessions the tar does not carry are *not* drops. Swiss-Prot is only part of
AFDB; the rest are TrEMBL entries, which still have to come one at a time.
Those are written to --remaining-out in the newline-delimited form that
fetch_structures.py --ids reads, so the two stages hand off by file.

    python3 scripts/fetch_bulk.py \
        --sequences /path/to/uniprot2sequence.p \
        --out-dir /path/to/structures \
        --manifest /path/to/structures/manifest-bulk.csv \
        --remaining-out /path/to/structures/remaining.txt

Re-running skips accessions already on disk, so the structures the per-file
run did land are kept. The tar is re-read from the start either way: the
stream has no resume point.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import pickle
import re
import sys
import tarfile
import tempfile
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone

from fetch_structures import (
    MANIFEST_FIELDS,
    USER_AGENT,
    ca_only_mmcif,
    output_name,
    three_to_one,
)

BULK_URL = ("https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
            "swissprot_cif_v{version}.tar")

# Archive members are named AF-<acc>-F<frag>-model_v<version>.cif.gz. Only F1
# is taken: AFDB fragments the handful of proteins over 2,700 residues, and
# CLIPZyme truncates at 650 anyway, so a fragment past the first is never used.
MEMBER_RE = re.compile(r"^AF-([0-9A-Za-z]+)-F1-model_v(\d+)\.cif\.gz$")


def bulk_url(version: int) -> str:
    """The Swiss-Prot bulk mmCIF tar for one AFDB version."""
    return BULK_URL.format(version=version)


def accession_from_member(name: str):
    """The accession in an archive member name, or None if it is not one we want."""
    m = MEMBER_RE.match(os.path.basename(name))
    return m.group(1) if m else None


def filter_member(acc, blob, sequence, out_dir, version, tmp_dir=None) -> dict:
    """CA-filter one gzipped mmCIF held in memory. Never raises.

    Takes the member's bytes still compressed: the worker gunzips them itself,
    so what crosses the process boundary is ~65 KB rather than the ~1.5 MB it
    expands to. At the rate this has to run, that difference is the IPC budget.

    `tmp_dir` holds the decompressed intermediate Biopython has to be handed a
    path to. It defaults to the system temp directory, which on a compute node
    is local disk: writing it next to the output instead costs two extra
    shared-filesystem operations per structure, and metadata latency on a
    parallel filesystem is what took the first run over its walltime.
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
    tmp = None
    try:
        cif = gzip.decompress(blob)
        fd, tmp = tempfile.mkstemp(dir=tmp_dir, suffix=".cif.part")
        with os.fdopen(fd, "wb") as fh:
            fh.write(cif)
        n_ca, resnames = ca_only_mmcif(tmp, dst, acc)
        row["status"] = "ok"
        row["n_ca"] = n_ca
        if sequence:
            row["seq_len"] = len(sequence)
            # A structure that disagrees with its sequence stays in the pool
            # and is reported; silently dropping it would hide the problem.
            row["seq_match"] = int(three_to_one(resnames) == sequence)
    except Exception as exc:  # noqa: BLE001 - one bad member must not stop the run
        row["status"] = "parse_failed"
        row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        if os.path.exists(dst):
            os.unlink(dst)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    return row


# Worker plumbing, as in fetch_structures.py: processes because the cost is
# Biopython parsing, which is GIL-bound, and a module-level task function
# because ProcessPoolExecutor has to pickle it.
_WORKER = {}


def _init_worker(out_dir, version, tmp_dir):
    _WORKER.update(out_dir=out_dir, version=version, tmp_dir=tmp_dir)


def _filter_task(task) -> dict:
    acc, blob, sequence = task
    return filter_member(acc, blob, sequence, **_WORKER)


def open_tar_stream(url, tar_file, timeout):
    """Open the archive. Returns (tarfile, label).

    A local file is opened seekable ("r"), so members we do not want are
    skipped by seeking past them. Only ~262k of the archive's ~570k members
    are ours, and over a socket ("r|") the rest still have to be read in full
    -- 29 GB of transfer to reach the ones we keep.
    """
    if tar_file:
        return tarfile.open(tar_file, mode="r"), tar_file
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    resp = urllib.request.urlopen(req, timeout=timeout)
    return tarfile.open(fileobj=resp, mode="r|"), url


def summarise_bulk(rows, requested) -> dict:
    """Count rows by status. 'absent' is a handoff, not a drop."""
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    ok = counts.get("ok", 0)
    cached = counts.get("cached", 0)
    return {
        "requested": requested,
        "pool": ok + cached,
        "ok": ok,
        "cached": cached,
        "absent": counts.get("absent", 0),
        "parse_failed": counts.get("parse_failed", 0),
        "coverage": ((ok + cached) / requested) if requested else 0.0,
        "seq_mismatched": sum(1 for r in rows if r.get("seq_match") == 0),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sequences", required=True,
                    help="uniprot2sequence.p; supplies the accession list and "
                         "the sequences the structures are checked against")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--manifest", required=True,
                    help="CSV written as members complete, so a killed job keeps its record")
    ap.add_argument("--remaining-out", required=True,
                    help="accessions the tar did not carry, in --ids form for "
                         "fetch_structures.py to pick up one at a time")
    ap.add_argument("--version", type=int, default=6,
                    help="AFDB model version (default 6)")
    ap.add_argument("--tar-url", help="override the Swiss-Prot tar URL")
    ap.add_argument("--tar-file",
                    help="read a already-downloaded tar instead of streaming; the "
                         "recovery path if the 37 GB stream keeps breaking")
    ap.add_argument("--workers", type=int, default=8,
                    help="worker processes; match --cpus-per-task")
    ap.add_argument("--tmp-dir",
                    help="where to put the decompressed intermediate; default is "
                         "the system temp directory, which on a compute node is "
                         "local disk. Never point this at shared storage.")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--limit", type=int,
                    help="stop after N archive members (for a trial run)")
    ap.add_argument("--max-parse-fail-frac", type=float, default=0.01,
                    help="exit non-zero if more than this fraction of members fail "
                         "to parse, so a systematic breakage cannot pass silently")
    args = ap.parse_args(argv)

    with open(args.sequences, "rb") as fh:
        sequences = pickle.load(fh)

    os.makedirs(args.out_dir, exist_ok=True)

    # Accessions already on disk are reported and then taken out of the wanted
    # set, so a rerun neither refetches nor re-parses them.
    rows = []
    wanted = set()
    for acc in sequences:
        dst = os.path.join(args.out_dir, output_name(acc, args.version))
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            rows.append({"uniprot_id": acc, "status": "cached",
                         "model_version": args.version, "n_ca": "",
                         "seq_len": "", "seq_match": "", "error": ""})
        else:
            wanted.add(acc)

    url = args.tar_url or bulk_url(args.version)
    print(f"accessions : {len(sequences):,}")
    print(f"on disk    : {len(rows):,} (cached)")
    print(f"wanted     : {len(wanted):,}")
    print(f"source     : {args.tar_file or url}")
    print(f"workers    : {args.workers}")
    sys.stdout.flush()

    tar, label = open_tar_stream(url, args.tar_file, args.timeout)
    found = set()
    scanned = 0
    written = 0

    with open(args.manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

        def record(row):
            nonlocal written
            writer.writerow(row)
            rows.append(row)
            written += 1
            if written % 1000 == 0:
                fh.flush()
                print(f"  written {written:,}  scanned {scanned:,}", flush=True)

        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.out_dir, args.version, args.tmp_dir),
        ) as pool:
            # In-flight work is capped because each task carries its member's
            # bytes: unbounded submission would hold the whole archive in RAM.
            max_inflight = args.workers * 4
            pending = set()
            with tar:
                for member in tar:
                    scanned += 1
                    if args.limit and scanned > args.limit:
                        break
                    if scanned % 50000 == 0:
                        print(f"  scanned {scanned:,}", flush=True)
                    acc = accession_from_member(member.name)
                    if acc is None or acc not in wanted:
                        continue
                    src = tar.extractfile(member)
                    if src is None:
                        continue
                    blob = src.read()
                    found.add(acc)
                    pending.add(pool.submit(
                        _filter_task, (acc, blob, sequences.get(acc))))
                    if len(pending) >= max_inflight:
                        done, pending = wait(pending, return_when=FIRST_COMPLETED)
                        for fut in done:
                            record(fut.result())
            for fut in pending:
                record(fut.result())

        absent = sorted(wanted - found)
        for acc in absent:
            record({"uniprot_id": acc, "status": "absent",
                    "model_version": args.version, "n_ca": "",
                    "seq_len": "", "seq_match": "",
                    "error": "not in Swiss-Prot bulk"})

    with open(args.remaining_out, "w") as fh:
        for acc in absent:
            fh.write(f"{acc}\n")

    s = summarise_bulk(rows, len(sequences))
    print("=" * 62)
    print(f"requested      : {s['requested']:,}")
    print(f"members scanned: {scanned:,}")
    print(f"pool           : {s['pool']:,}  (ok {s['ok']:,}, cached {s['cached']:,})")
    print(f"coverage       : {100 * s['coverage']:.2f}%  of the requested pool")
    print(f"absent         : {s['absent']:,}   (not in Swiss-Prot -> {args.remaining_out})")
    print(f"parse_failed   : {s['parse_failed']:,}")
    print(f"seq mismatched : {s['seq_mismatched']:,}   (in pool, but structure != sequence)")
    print(f"finished       : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    print("=" * 62)

    attempted = s["ok"] + s["parse_failed"]
    frac = (s["parse_failed"] / attempted) if attempted else 0.0
    if frac > args.max_parse_fail_frac:
        print(f"FAILED: parse failure fraction {frac:.3f} exceeds "
              f"--max-parse-fail-frac {args.max_parse_fail_frac}", file=sys.stderr)
        return 1
    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
