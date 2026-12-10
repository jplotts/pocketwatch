#!/usr/bin/env python3
"""Build the pocket residue index for modes B, C and D.

EnzymeCAGE ships `pocket_info.csv` as `UniprotID,pocket_residues`, where the
residue numbers are 1-based `auth_seq_id` values from the AlphaFold model. That
is already the schema the selector wants, so this is a filter, not an
extraction. Three things are checked here rather than at load time, because a
bad row would otherwise surface as a swallowed exception and a silently
shorter pool:

  size floor        A pocket of a handful of residues is not a kNN
                    neighbourhood. CLIPZyme builds its graph with
                    knn_graph(pos, 10), so a subgraph below 11 nodes is
                    complete rather than local, and at one or two nodes the
                    edge list is empty and the encoder sees isolated points.

  numbering         Node index is taken as `resnum - 1`, which holds only if
                    the structure numbers its residues 1..N with no gaps.
                    AlphaFold models do, but it is asserted per enzyme instead
                    of assumed for all of them.

  bound             A residue number past the last node would index out of
                    range once the graph is subset.

Pockets are also only available for the enzymes EnzymeCAGE covered, which is
AlphaFill-dependent and so not a random subset of the pool. The accession list
written alongside the pickle is the pool modes B/C/D actually run on.

    python3 scripts/make_pockets.py \
        --pocket-info /path/to/pockets/pocket_info.csv \
        --structures-dir /path/to/structures \
        --out /path/to/datasets/pockets.p \
        --pool-list /path/to/datasets/pocket_pool.txt
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import statistics
import sys

# knn_size in CLIPZyme's own protein_args. A pocket needs more nodes than the
# graph has neighbours for the subgraph to be a neighbourhood at all.
KNN_SIZE = 10
MIN_RESIDUES = KNN_SIZE + 1


def parse_pocket_info(path):
    """UniProt id -> sorted 1-based residue numbers.

    The shipped lists are string-sorted ("269,27,276"), so every value is
    converted to int before anything orders or compares them.
    """
    pockets = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            residues = [int(v) for v in row["pocket_residues"].split(",") if v.strip()]
            pockets[row["UniprotID"]] = sorted(set(residues))
    return pockets


def structure_residues(path):
    """The auth_seq_id of every CA atom, in file order."""
    numbers = []
    with open(path) as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            fields = line.split()
            if fields[3] == "CA":
                numbers.append(int(fields[15]))
    return numbers


def select(pockets, residues_of, min_residues=MIN_RESIDUES):
    """Keep the pockets that can be turned into a graph.

    `residues_of` maps a UniProt id to its structure's residue numbers, or to
    None when no structure is held. Size is checked first so that a pocket
    below the floor costs no file read.
    """
    kept, dropped = {}, {
        "below size floor": 0,
        "no structure": 0,
        "numbering not 1..N": 0,
        "residue past last node": 0,
    }
    for uniprot_id, pocket in pockets.items():
        if len(pocket) < min_residues:
            dropped["below size floor"] += 1
            continue
        numbers = residues_of(uniprot_id)
        if numbers is None:
            dropped["no structure"] += 1
            continue
        if numbers != list(range(1, len(numbers) + 1)):
            dropped["numbering not 1..N"] += 1
            continue
        if pocket[-1] > len(numbers):
            dropped["residue past last node"] += 1
            continue
        kept[uniprot_id] = pocket
    return kept, dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pocket-info", required=True,
                    help="EnzymeCAGE pockets/pocket_info.csv")
    ap.add_argument("--structures-dir", required=True,
                    help="the directory holding the AlphaFold mmCIF files")
    ap.add_argument("--out", required=True, help="the pickle to write")
    ap.add_argument("--pool-list",
                    help="if given, the kept accessions are written here, one "
                         "per line, for restricting the index set")
    ap.add_argument("--version", type=int, default=6)
    ap.add_argument("--min-residues", type=int, default=MIN_RESIDUES)
    args = ap.parse_args(argv)

    pockets = parse_pocket_info(args.pocket_info)
    print(f"pocket_info   : {len(pockets):,} rows in {args.pocket_info}")

    def residues_of(uniprot_id):
        path = os.path.join(args.structures_dir,
                            f"AF-{uniprot_id}-F1-model_v{args.version}.cif")
        if not os.path.exists(path):
            return None
        return structure_residues(path)

    kept, dropped = select(pockets, residues_of, args.min_residues)
    print(f"size floor    : {args.min_residues} residues")
    for reason in sorted(dropped):
        print(f"  dropped {reason:<24} {dropped[reason]:>8,}")
    if not kept:
        print("ERROR: no pocket survived the filters", file=sys.stderr)
        return 1

    sizes = sorted(len(v) for v in kept.values())
    quantile = lambda f: sizes[int(f * (len(sizes) - 1))]
    print(f"kept          : {len(kept):,}")
    print(f"pocket size   : median {statistics.median(sizes):.0f}  "
          f"p25 {quantile(0.25)}  p75 {quantile(0.75)}  "
          f"min {sizes[0]}  max {sizes[-1]}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as fh:
        pickle.dump(kept, fh)
    print(f"wrote {args.out} ({os.path.getsize(args.out):,} bytes)")

    if args.pool_list:
        with open(args.pool_list, "w") as fh:
            fh.write("\n".join(sorted(kept)) + "\n")
        print(f"wrote {args.pool_list} ({len(kept):,} accessions)")

    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
