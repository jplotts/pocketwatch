#!/usr/bin/env python3
"""Give every structure the v4 filename CLIPZyme's dataset expects.

`create_protein_graph` builds its path as

    AF-{uniprot_id}-F1-model_v4.cif

with the version hardcoded (`enzyme_screening.py:40`). AFDB no longer serves
v4, so our files are v6 and say so -- recording a version we did not fetch
would destroy the provenance the manifest exists to keep.

Rather than copy that method's ~60 lines into an override to change one
string, this builds a directory of symlinks under the v4 name pointing at the
v6 files. `protein_structures_dir` points here; the real structures keep their
true names, and nothing in the pinned source is touched.

Links are relative, so the data directory can be moved or copied wholesale.

    python3 scripts/link_v4_names.py \
        --structures-dir /path/to/structures \
        --link-dir /path/to/structures-v4-links
"""

from __future__ import annotations

import argparse
import os
import sys

SUFFIX = "-F1-model_v{version}.cif"


def source_name(acc, version):
    """The real filename, carrying the version we actually fetched."""
    return f"AF-{acc}" + SUFFIX.format(version=version)


def link_name(acc, compat_version=4):
    """The filename the pinned dataset constructs."""
    return f"AF-{acc}" + SUFFIX.format(version=compat_version)


def accession_of(filename, version):
    """The accession in a real structure filename, or None."""
    suffix = SUFFIX.format(version=version)
    if filename.startswith("AF-") and filename.endswith(suffix):
        return filename[3:-len(suffix)]
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures-dir", required=True)
    ap.add_argument("--link-dir", required=True)
    ap.add_argument("--version", type=int, default=6, help="the version we hold")
    ap.add_argument("--compat-version", type=int, default=4,
                    help="the version the pinned dataset asks for")
    args = ap.parse_args(argv)

    os.makedirs(args.link_dir, exist_ok=True)
    rel = os.path.relpath(args.structures_dir, args.link_dir)

    linked = skipped = 0
    for entry in os.scandir(args.structures_dir):
        acc = accession_of(entry.name, args.version)
        if acc is None:
            continue
        dst = os.path.join(args.link_dir, link_name(acc, args.compat_version))
        if os.path.islink(dst) or os.path.exists(dst):
            skipped += 1
            continue
        os.symlink(os.path.join(rel, entry.name), dst)
        linked += 1
        if linked % 50000 == 0:
            print(f"  linked {linked:,}", flush=True)

    print(f"structures : {args.structures_dir}")
    print(f"links      : {args.link_dir}")
    print(f"created    : {linked:,}")
    print(f"already    : {skipped:,}")
    if linked + skipped == 0:
        print(f"FAILED: no v{args.version} structures found", file=sys.stderr)
        return 1
    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
