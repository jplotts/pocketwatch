#!/usr/bin/env python3
"""Compare mode A's embeddings against the published ones, enzyme by enzyme.

Mode A re-encodes the screening pool with CLIPZyme's published checkpoint, so
the embeddings it produces should be the ones the authors produced. They
shipped theirs: `clipzyme_screening_set.p` is a dict of UniProt ID to
precomputed protein embedding.

That makes this the cheapest reproduction test available, and the only one that
needs no reaction encoder, no splits and no ranking metric. If the per-enzyme
cosine sits at ~1.0 across the pool, mode A is a faithful rebuild and can serve
as the baseline modes B/C/D are measured against. If it does not, the
difference is in our structures or our graph construction, which is worth
knowing before three more runs are measured against a bad reference.

Reports the distribution and writes a per-enzyme CSV. No threshold is applied
unless --min-cosine is given: what counts as "matches the paper" is a
pre-registered decision, not this script's to make.

    singularity exec --bind "${DATA_DIR}:${DATA_DIR}" pocketwatch-base.sif \
        python3 scripts/compare_mode_a.py \
            --hiddens-dir "${PW_RESULTS}/inference" \
            --reference "${DATA_DIR}/clipzyme_screening_set.p" \
            --out "${PW_RESULTS}/compare_mode_a.csv"
"""

from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys

# Above this many keys the file is a per-enzyme mapping, not a few named
# columns. The published file has a handful; the mapping has ~261k.
COLUMNAR_MAX_KEYS = 64

# Reported as counts, not as a verdict. They bracket the range where a
# disagreement stops looking like arithmetic and starts looking like a
# different graph.
THRESHOLDS = (0.9999, 0.999, 0.99, 0.95, 0.9)


def accession_of(filename):
    """The UniProt ID a hiddens filename refers to.

    Upstream's screening path writes `sample_<id>.protein.pt` and recovers the
    id by splitting on '_'; the main.py path writes `<id>.hiddens`. Both are
    accepted, since which one a run produced depends on the entrypoint.
    """
    stem = os.path.basename(filename).split(".")[0]
    prefix = "sample_"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    return stem


def find_hiddens(hiddens_dir, suffix=".hiddens"):
    """Every hiddens file under a directory, sorted, as (accession, path)."""
    found = []
    for root, _dirs, files in os.walk(hiddens_dir):
        for name in files:
            if name.endswith(suffix):
                found.append((accession_of(name), os.path.join(root, name)))
    found.sort()
    return found


def summarise(cosines, thresholds=THRESHOLDS):
    """Distribution of a list of cosines, plus how many fall below each bound.

    Pure, so the reporting is testable without reading a single embedding.
    """
    if not cosines:
        return {}
    ordered = sorted(cosines)
    n = len(ordered)

    def at(frac):
        return ordered[min(n - 1, int(frac * n))]

    return {
        "n": n,
        "min": ordered[0],
        "p01": at(0.01),
        "p05": at(0.05),
        "median": at(0.50),
        "mean": sum(ordered) / n,
        "max": ordered[-1],
        "below": {t: sum(1 for c in ordered if c < t) for t in thresholds},
    }


def as_vector(obj, torch):
    """A 1-D float tensor out of whatever one embedding was stored as.

    Our files are {'hidden': tensor}; the published set may hold a bare tensor
    or an array. Anything else raises rather than being guessed at, because a
    silently wrong unwrap would show up as a low cosine and be read as a
    failed reproduction.
    """
    if torch.is_tensor(obj):
        return obj.detach().flatten().float()
    if hasattr(obj, "__array__"):
        return torch.as_tensor(obj).flatten().float()
    if isinstance(obj, dict):
        tensors = [v for v in obj.values()
                   if torch.is_tensor(v) or hasattr(v, "__array__")]
        if len(tensors) == 1:
            return as_vector(tensors[0], torch)
        raise ValueError(
            f"embedding dict has {len(tensors)} array-like values, keys="
            f"{sorted(obj)[:8]}; cannot tell which is the embedding")
    raise ValueError(f"cannot read an embedding out of {type(obj).__name__}")


def describe(obj, torch):
    """One line per key: enough to see what an unexpected layout actually is."""
    lines = []
    for key in list(obj)[:12]:
        v = obj[key]
        shape = getattr(v, "shape", None)
        extra = f" shape={tuple(shape)}" if shape is not None else ""
        if isinstance(v, (list, tuple)):
            extra = f" len={len(v)} of {type(v[0]).__name__ if v else '?'}"
        lines.append(f"  {key!r}: {type(v).__name__}{extra}")
    return "\n".join(lines)


def load_reference(path, torch):
    """uniprot_id -> embedding, from either layout the published file uses.

    Zenodo describes clipzyme_screening_set.p as a dict of UniProt IDs to
    precomputed embeddings, but it ships columnar: a handful of keys holding
    one sequence of ids and one matrix whose rows line up with them. Both are
    accepted. The key names are not assumed -- only that exactly one value is
    a sequence of strings and exactly one is a 2-D array -- so this does not
    break if the published names differ from what we expect.
    """
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, dict):
        raise ValueError(f"{path} holds {type(obj).__name__}, expected a dict")

    # A columnar container holds a few named fields; a per-id mapping holds one
    # entry per enzyme. Nothing in between is a layout this file would have.
    if len(obj) > COLUMNAR_MAX_KEYS:
        return obj

    ids, matrix = [], []
    for key, value in obj.items():
        if isinstance(value, (list, tuple)) and value and isinstance(value[0], str):
            ids.append((key, list(value)))
            continue
        if torch.is_tensor(value) or hasattr(value, "__array__"):
            t = value if torch.is_tensor(value) else torch.as_tensor(value)
            if t.dim() == 2:
                matrix.append((key, t))
    if len(ids) != 1 or len(matrix) != 1:
        raise ValueError(
            f"{path} has {len(obj)} keys; expected one sequence of ids and one "
            f"2-D matrix, found {len(ids)} and {len(matrix)}:\n"
            + describe(obj, torch))
    (id_key, id_list), (mat_key, mat) = ids[0], matrix[0]
    if len(id_list) != mat.shape[0]:
        raise ValueError(
            f"{path}: {mat_key} has {mat.shape[0]} rows but {id_key} has "
            f"{len(id_list)} ids; they do not line up")
    print(f"reference  : columnar, ids from {id_key!r}, "
          f"embeddings from {mat_key!r} {tuple(mat.shape)}")
    return dict(zip(id_list, mat))


def load_one(path, torch):
    """One embedding. torch.load for .pt, plain pickle for .hiddens."""
    if path.endswith(".pt"):
        return as_vector(torch.load(path, map_location="cpu"), torch)
    with open(path, "rb") as fh:
        return as_vector(pickle.load(fh), torch)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hiddens-dir", required=True,
                    help="the run's inference directory, walked recursively")
    ap.add_argument("--reference", required=True,
                    help="clipzyme_screening_set.p")
    ap.add_argument("--out", help="per-enzyme CSV: uniprot_id,cosine")
    ap.add_argument("--suffix", default=".hiddens",
                    help="embedding file suffix (default .hiddens)")
    ap.add_argument("--min-cosine", type=float,
                    help="if given, exit 1 when more than --max-below-frac of "
                         "the overlap falls below this. The pre-registered "
                         "tolerance goes here")
    ap.add_argument("--max-below-frac", type=float, default=0.0,
                    help="fraction allowed below --min-cosine (default 0.0)")
    args = ap.parse_args(argv)

    import torch  # only here, so --help works outside the container

    ours = find_hiddens(args.hiddens_dir, args.suffix)
    if not ours:
        print(f"ERROR: no *{args.suffix} under {args.hiddens_dir}", file=sys.stderr)
        return 1
    print(f"ours       : {len(ours):,} files under {args.hiddens_dir}")

    try:
        reference = load_reference(args.reference, torch)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"reference  : {len(reference):,} enzymes in {args.reference}")

    rows, cosines, unmatched, dim = [], [], [], None
    for acc, path in ours:
        if acc not in reference:
            unmatched.append(acc)
            continue
        a = load_one(path, torch)
        b = as_vector(reference[acc], torch)
        if dim is None:
            dim = (a.numel(), b.numel())
            print(f"dims       : ours {dim[0]}, reference {dim[1]}")
        if a.numel() != b.numel():
            print(f"ERROR: {acc} is {a.numel()} wide, reference is {b.numel()}",
                  file=sys.stderr)
            return 1
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        rows.append((acc, cos))
        cosines.append(cos)

    if unmatched:
        # Either a naming mismatch or enzymes outside the published set. Both
        # change what the comparison covers, so neither is quietly skipped.
        print(f"unmatched  : {len(unmatched):,} of ours are not in the "
              f"reference; first few: {sorted(unmatched)[:5]}")
    missing = len(reference) - len(rows)
    if missing > 0:
        print(f"not run    : {missing:,} reference enzymes have no embedding here")

    if not rows:
        print("ERROR: no enzyme appears in both; check the filename convention "
              "against --suffix and accession_of()", file=sys.stderr)
        return 1

    stats = summarise(cosines)
    print("-" * 56)
    print(f"compared   : {stats['n']:,}")
    for key in ("min", "p01", "p05", "median", "mean", "max"):
        print(f"  {key:<8} {stats[key]:.6f}")
    for t in THRESHOLDS:
        n = stats["below"][t]
        print(f"  below {t:<7} {n:>8,}  ({n / stats['n']:.4%})")

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["uniprot_id", "cosine"])
            w.writerows(sorted(rows, key=lambda r: r[1]))
        print(f"wrote      : {args.out}  (worst first)")

    print("-" * 56)
    if args.min_cosine is not None:
        below = sum(1 for c in cosines if c < args.min_cosine)
        frac = below / len(cosines)
        print(f"gate       : {below:,} of {len(cosines):,} ({frac:.4%}) below "
              f"{args.min_cosine}, allowed {args.max_below_frac:.4%}")
        if frac > args.max_below_frac:
            print("RESULT: FAILED")
            return 1

    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
