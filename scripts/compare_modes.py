#!/usr/bin/env python3
"""Rank two or more modes against each other by EC-neighbour retrieval.

What this measures, and what it does not
----------------------------------------
"Better" needs a task. The embeddings a mode produces are not better or worse
on their own, so this scores them on a retrieval task built from the labels we
already hold: for a query enzyme, rank every other enzyme by cosine similarity
and ask where the enzymes sharing its EC number land. An encoder that keeps
functional structure puts them near the top; one that has thrown that
information away scatters them.

This is not CLIPZyme's own metric. The paper screens *reactions* against
enzymes, which needs the reaction encoder run over a query set -- a GPU job
that does not exist in this repo yet. EC-neighbour retrieval needs no new run,
uses the same ground truth (`ec2uniprot.p`) the screening set was built from,
and bears directly on the question the ablation asks: does a pocket-only
representation still know what an enzyme does? Treat it as the intrinsic
measure and the reaction metric, when it exists, as the extrinsic one.

How the comparison is kept fair
-------------------------------
Every mode is scored on the identical candidate set -- the intersection of the
accessions all modes produced, further restricted to those carrying an EC
label -- and on the identical queries. Mode B runs on a smaller pool than mode
A, so without the intersection the modes would be scored on different enzymes
and the difference would partly be the pool.

Because the queries are shared, the modes can be compared per query rather
than only in aggregate: the paired difference in average precision, how many
queries each mode wins, and a bootstrap interval on the mean difference. A
difference whose interval straddles zero is not a difference.

    python3 scripts/compare_modes.py \
        --mode A=/path/to/results/mode-a \
        --mode B=/path/to/results/mode-b \
        --ec2uniprot /path/to/ec2uniprot.p \
        --out /path/to/results/mode_comparison.csv
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import os
import pickle
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mode_a import (  # noqa: E402
    find_hiddens,
    load_one,
    load_reference,
)

KS = (1, 10, 100)
BOOTSTRAP_ITERS = 2000


def parse_mode(spec):
    """"NAME=PATH" -> (name, path)."""
    if "=" not in spec:
        raise ValueError(f"--mode wants NAME=PATH, got {spec!r}")
    name, path = spec.split("=", 1)
    if not name or not path:
        raise ValueError(f"--mode wants NAME=PATH, got {spec!r}")
    return name, path


def uniprot_to_ecs(ec2uniprot):
    """Invert EC -> [uniprot] into uniprot -> frozenset of ECs."""
    out = collections.defaultdict(set)
    for ec, uniprots in ec2uniprot.items():
        for uniprot in uniprots:
            out[uniprot].add(ec)
    return {k: frozenset(v) for k, v in out.items()}


def queryable(accessions, u2ec):
    """Indices sharing an EC with at least one other accession.

    Counting group sizes is linear, so which enzymes can serve as queries is
    known before any relevance set is materialised.
    """
    sizes = collections.defaultdict(int)
    for accession in accessions:
        for ec in u2ec.get(accession, ()):
            sizes[ec] += 1
    return [index for index, accession in enumerate(accessions)
            if any(sizes[ec] > 1 for ec in u2ec.get(accession, ()))]


def relevant_sets(accessions, u2ec, only=None):
    """For each index in `only`, the other accessions sharing at least one EC.

    `only` matters at this scale. EC groups run to 1,348 members in the pocket
    pool, so materialising relevance for every candidate is ~46M set
    insertions and well over a gigabyte -- for sets that all but the sampled
    queries would never be read. Passing the queries keeps it proportional to
    the sample. `only=None` builds all of them, which is what a pool small
    enough to score exhaustively wants.
    """
    members = collections.defaultdict(list)
    for index, accession in enumerate(accessions):
        for ec in u2ec.get(accession, ()):
            members[ec].append(index)
    wanted = range(len(accessions)) if only is None else only
    relevant = {}
    for index in wanted:
        group = set()
        for ec in u2ec.get(accessions[index], ()):
            group.update(members[ec])
        group.discard(index)
        if group:
            relevant[index] = np.array(sorted(group), dtype=np.int64)
    return relevant


def ranks_of(similarity, relevant, self_index):
    """1-based rank of each relevant item, with the query itself removed.

    Counting how many scores beat each relevant score is cheaper than sorting
    the whole row: EC groups have a median of three members, so the relevant
    set is tiny and the row is not.
    """
    scores = similarity[relevant]
    beaten = (similarity[:, None] > scores[None, :]).sum(axis=0)
    # The query outranks every relevant item by construction (cosine 1 with
    # itself), so it is counted once in every column and subtracted once.
    self_beats = (similarity[self_index] > scores).astype(np.int64)
    return beaten - self_beats + 1


def metrics_from_ranks(ranks, ks=KS):
    """Reciprocal rank, hit rates and average precision for one query."""
    ranks = np.sort(np.asarray(ranks, dtype=np.int64))
    first = int(ranks[0])
    positions = np.arange(1, len(ranks) + 1, dtype=np.float64)
    out = {
        "reciprocal_rank": 1.0 / first,
        "average_precision": float((positions / ranks).mean()),
        "first_rank": first,
        "n_relevant": len(ranks),
    }
    for k in ks:
        out[f"hit@{k}"] = 1.0 if first <= k else 0.0
    return out


def chance_hit_rate(n_relevant, n_candidates, k):
    """Hit@k if the ranking carried no information.

    Sampling without replacement, so the chance of missing every relevant item
    in k draws is the product of the per-draw misses. This is what tells you
    whether a hit rate is a result or a restatement of how many relevant items
    there are.
    """
    if k >= n_candidates:
        return 1.0
    miss = 1.0
    for i in range(k):
        remaining = n_candidates - 1 - i
        if remaining <= 0:
            return 1.0
        miss *= max(0.0, (remaining - n_relevant)) / remaining
    return 1.0 - miss


def bootstrap_ci(deltas, iters=BOOTSTRAP_ITERS, seed=0, alpha=0.05):
    """Percentile interval for the mean of paired differences."""
    deltas = np.asarray(deltas, dtype=np.float64)
    if len(deltas) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = np.empty(iters, dtype=np.float64)
    for i in range(iters):
        means[i] = deltas[rng.integers(0, len(deltas), len(deltas))].mean()
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def load_embeddings(path, torch):
    """A mode's embeddings as accession -> vector.

    Accepts either a run's inference directory or a columnar pickle, so the
    published screening set can be compared alongside our own runs.
    """
    if os.path.isdir(path):
        found = find_hiddens(path)
        if not found:
            raise SystemExit(f"no .hiddens files under {path}")
        return {accession: load_one(file_path, torch)
                for accession, file_path in found}
    return load_reference(path, torch)


def matrix_for(embeddings, accessions, torch):
    """Rows in `accessions` order, L2-normalised so cosine is a dot product."""
    stacked = np.stack([
        np.asarray(embeddings[a], dtype=np.float32).reshape(-1)
        for a in accessions])
    norms = np.linalg.norm(stacked, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return stacked / norms


def score_mode(matrix, query_indices, relevant, ks=KS):
    """Per-query metrics for one mode, in query order."""
    rows = []
    for query_index in query_indices:
        similarity = matrix @ matrix[query_index]
        ranks = ranks_of(similarity, relevant[query_index], query_index)
        rows.append(metrics_from_ranks(ranks, ks))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", action="append", required=True, metavar="NAME=PATH",
                    help="a run's inference directory, or a columnar pickle. "
                         "Repeat it; the first two are compared pairwise")
    ap.add_argument("--ec2uniprot", required=True, help="ec2uniprot.p")
    ap.add_argument("--queries", type=int, default=2000,
                    help="how many query enzymes to score (0 for all)")
    ap.add_argument("--candidates", type=int, default=0,
                    help="subsample the candidate pool, for a quick check")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default=",".join(str(k) for k in KS))
    ap.add_argument("--out", help="per-query metrics, as CSV")
    args = ap.parse_args(argv)

    import torch  # noqa: F401  (only needed to unpickle the embeddings)

    ks = tuple(int(k) for k in args.ks.split(","))
    modes = [parse_mode(spec) for spec in args.mode]
    if len(modes) < 2:
        raise SystemExit("give at least two --mode arguments")

    embeddings = {}
    for name, path in modes:
        embeddings[name] = load_embeddings(path, torch)
        print(f"{name:<10} {len(embeddings[name]):>8,} embeddings  {path}")

    with open(args.ec2uniprot, "rb") as fh:
        u2ec = uniprot_to_ecs(pickle.load(fh))
    print(f"{'labels':<10} {len(u2ec):>8,} enzymes carry an EC")

    shared = set.intersection(*(set(v) for v in embeddings.values()))
    candidates = sorted(shared & set(u2ec))
    print(f"{'shared':<10} {len(shared):>8,} in every mode")
    print(f"{'candidates':<10} {len(candidates):>8,} of those carry an EC")
    if args.candidates and args.candidates < len(candidates):
        candidates = sorted(random.Random(args.seed).sample(candidates,
                                                            args.candidates))
        print(f"{'sampled':<10} {len(candidates):>8,} candidates")
    if len(candidates) < 2:
        raise SystemExit("fewer than two candidates; nothing to rank")

    query_pool = queryable(candidates, u2ec)
    if not query_pool:
        raise SystemExit("no candidate shares an EC with another candidate")
    print(f"{'queryable':<10} {len(query_pool):>8,} have an EC-neighbour in the pool")
    if args.queries and args.queries < len(query_pool):
        query_pool = sorted(random.Random(args.seed).sample(query_pool,
                                                            args.queries))
    relevant = relevant_sets(candidates, u2ec, only=query_pool)
    print(f"{'queries':<10} {len(query_pool):>8,} scored")
    group_sizes = np.array([len(relevant[q]) for q in query_pool])
    print(f"{'relevant':<10} median {int(np.median(group_sizes))}, "
          f"max {int(group_sizes.max())} per query")

    per_mode = {}
    for name, _path in modes:
        matrix = matrix_for(embeddings[name], candidates, torch)
        per_mode[name] = score_mode(matrix, query_pool, relevant, ks)
        del matrix

    columns = ["reciprocal_rank", "average_precision"] + [f"hit@{k}" for k in ks]
    # Collected rather than printed directly: this is the result, and stdout
    # from a batch or srun job is the easiest thing in the pipeline to lose.
    report = []
    report.append(f"candidates {len(candidates):,}   queries {len(query_pool):,}"
                  f"   relevant per query: median "
                  f"{int(np.median(group_sizes))}, max {int(group_sizes.max())}")
    report.append("")
    header = f"{'mode':<10}" + "".join(f"{c:>18}" for c in ["MRR", "MAP"]
                                       + [f'hit@{k}' for k in ks])
    report.append(header)
    report.append("-" * len(header))
    for name, _path in modes:
        rows = per_mode[name]
        values = [np.mean([r["reciprocal_rank"] for r in rows]),
                  np.mean([r["average_precision"] for r in rows])]
        values += [np.mean([r[f"hit@{k}"] for r in rows]) for k in ks]
        report.append(f"{name:<10}" + "".join(f"{v:>18.4f}" for v in values))
    chance = [np.mean([chance_hit_rate(len(relevant[q]), len(candidates), k)
                       for q in query_pool]) for k in ks]
    report.append(f"{'chance':<10}" + f"{'':>18}{'':>18}"
                  + "".join(f"{c:>18.4f}" for c in chance))

    # Every pair, not just the first two. With four modes the interesting
    # comparison is not only A against each ablation but B against D: that is
    # the one that says whether the pocket carries information its residue
    # count does not already explain.
    report.append("")
    report.append(f"paired on {len(query_pool):,} shared queries, "
                  "average precision:")
    for first, second in itertools.combinations([m[0] for m in modes], 2):
        deltas = np.array([x["average_precision"] - y["average_precision"]
                           for x, y in zip(per_mode[first], per_mode[second])])
        low, high = bootstrap_ci(deltas, seed=args.seed)
        wins = int((deltas > 0).sum())
        losses = int((deltas < 0).sum())
        if low <= 0.0 <= high:
            verdict = "no separation"
        else:
            verdict = f"{first if deltas.mean() > 0 else second} better"
        report.append(
            f"  {first:>3} - {second:<3} {deltas.mean():+.4f}  "
            f"95% CI [{low:+.4f}, {high:+.4f}]  "
            f"wins {wins:>6,}/{losses:<6,} ties {len(deltas) - wins - losses:>6,}  "
            f"{verdict}")

    print()
    for line in report:
        print(line)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["accession", "n_relevant"]
                            + [f"{name}_{c}" for name, _ in modes
                               for c in columns])
            for i, query_index in enumerate(query_pool):
                row = [candidates[query_index], len(relevant[query_index])]
                for name, _ in modes:
                    row += [per_mode[name][i][c] for c in columns]
                writer.writerow(row)
        print(f"wrote {args.out}")
        summary_path = os.path.splitext(args.out)[0] + ".summary.txt"
        with open(summary_path, "w") as fh:
            fh.write("\n".join(report) + "\n")
        print(f"wrote {summary_path}")

    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
