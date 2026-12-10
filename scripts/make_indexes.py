#!/usr/bin/env python3
"""Build the index pickles CLIPZyme's dataset opens unconditionally.

`enzyme_screening.py:134-149` loads four files inside one try block, and a
missing one raises before anything runs. All four are derived, so they are
built here rather than uploaded, into the directory bound over /home/datasets:

  uniprot2sequence_standard_set_structs.p
                           The dataset itself. `set_args` (line 356) hardcodes
                           this path and `load_dataset` assigns it straight to
                           self.uniprot2sequence, so it is just the id ->
                           sequence mapping. Zenodo ships that mapping as
                           uniprot2sequence.p; the _standard_set_structs name
                           is upstream's own filtered copy, never published.
                           Written here as uniprot2sequence.p restricted to the
                           ids below, which changes no result: line 182 already
                           skips every id missing from alphafold_enzymes.p.

  alphafold_enzymes.p      Used only as a membership test at line 182:
                           `if uniprot_id not in self.alphafold_files: skip`.
                           Built from manifest.csv, so the enzymes CLIPZyme
                           considers are exactly the ones we hold a structure
                           for -- the 287 we could not get are dropped by
                           name rather than by a swallowed exception.

  quickprot_caches.p       Loaded at line 138 and never referenced again
                           anywhere in the file. Written empty.

  uniprot2msa_embedding.p  Loaded unconditionally, but only read behind
                           `use_protein_msa`, which is false for mode A.
                           Written empty.

    python3 scripts/make_indexes.py \
        --manifest /path/to/structures/manifest.csv \
        --out-dir /path/to/datasets

`--restrict-to` narrows the pool to a list of accessions. Modes B, C and D run
only on enzymes that have a pocket, and the pool is whatever
alphafold_enzymes.p lists, so restricting the index set is how those modes get
a shorter run without any other difference.
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys

# Statuses that mean a usable structure is on disk. Must match the manifest
# vocabulary in fetch_structures.py.
PRESENT = ("ok", "cached")


def ids_with_structures(manifest_path, present=PRESENT):
    """UniProt IDs the manifest records as having a structure on disk."""
    present = set(present)
    ids, by_status = set(), {}
    with open(manifest_path, newline="") as fh:
        for row in csv.DictReader(fh):
            status = row["status"]
            by_status[status] = by_status.get(status, 0) + 1
            if status in present:
                ids.add(row["uniprot_id"])
    return ids, by_status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="structures/manifest.csv")
    ap.add_argument("--sequences", required=True,
                    help="the published uniprot2sequence.p")
    ap.add_argument("--out-dir", required=True,
                    help="the directory bound over /home/datasets")
    ap.add_argument("--structures-dir",
                    help="if given, every id is checked against a real file "
                         "instead of trusting the manifest")
    ap.add_argument("--version", type=int, default=6)
    ap.add_argument("--restrict-to",
                    help="a file of accessions, one per line. The pool becomes "
                         "the intersection with the manifest, which is how a "
                         "mode that needs a pocket gets an index set holding "
                         "only the enzymes it can run on")
    ap.add_argument("--limit", type=int,
                    help="keep only the first N ids, for a smoke run. The pool is "
                         "whatever alphafold_enzymes.p contains, since line 182 "
                         "skips every id missing from it -- so a short index is a "
                         "short run, with no other change")
    args = ap.parse_args(argv)

    ids, by_status = ids_with_structures(args.manifest)
    if args.restrict_to:
        with open(args.restrict_to) as fh:
            keep = {line.strip() for line in fh if line.strip()}
        absent = keep - ids
        if absent:
            # The restriction list is derived from the same structures the
            # manifest records, so an id in one and not the other means they
            # were built from different runs.
            print(f"ERROR: {len(absent):,} ids in {args.restrict_to} are not in "
                  f"the manifest; first few: {sorted(absent)[:5]}", file=sys.stderr)
            return 1
        ids = ids & keep
        print(f"restricted : {len(ids):,} ids from {args.restrict_to}")
    if args.limit:
        # Sorted so the subset is the same on every run and the smoke test is
        # reproducible rather than whatever the set happened to iterate as.
        ids = set(sorted(ids)[: args.limit])
        print(f"limited to : {len(ids):,} ids")
    print(f"manifest   : {args.manifest}")
    for status in sorted(by_status):
        print(f"  {status:<14} {by_status[status]:>8,}")
    print(f"with structure: {len(ids):,}")

    if args.structures_dir:
        # Trusting the manifest is fine, but this is the one place where a
        # disagreement between record and disk would silently shrink the pool.
        missing = {i for i in ids
                   if not os.path.exists(os.path.join(
                       args.structures_dir, f"AF-{i}-F1-model_v{args.version}.cif"))}
        if missing:
            print(f"ERROR: {len(missing):,} ids in the manifest have no file; "
                  f"first few: {sorted(missing)[:5]}", file=sys.stderr)
            return 1
        print(f"verified   : every id has a file under {args.structures_dir}")

    with open(args.sequences, "rb") as fh:
        sequences = pickle.load(fh)
    absent = ids - set(sequences)
    if absent:
        # The manifest was built by walking this same mapping, so a gap means
        # the two files are from different runs and the pool is not what the
        # manifest describes.
        print(f"ERROR: {len(absent):,} ids in the manifest are absent from "
              f"{args.sequences}; first few: {sorted(absent)[:5]}", file=sys.stderr)
        return 1
    subset = {i: sequences[i] for i in ids}
    print(f"sequences  : {len(subset):,} of {len(sequences):,} in {args.sequences}")

    os.makedirs(args.out_dir, exist_ok=True)
    written = []
    for name, obj in (("uniprot2sequence_standard_set_structs.p", subset),
                      ("alphafold_enzymes.p", ids),
                      ("quickprot_caches.p", {}),
                      ("uniprot2msa_embedding.p", {})):
        path = os.path.join(args.out_dir, name)
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
        written.append((name, os.path.getsize(path)))

    print("-" * 56)
    for name, size in written:
        print(f"wrote {name:<26} {size:>10,} bytes")
    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
