"""PocketWatch's datasets: CLIPZyme's screening dataset, per mode.

Mode A is upstream's dataset with two unavoidable deviations, documented
below. Modes B, C and D subclass it and differ from each other in exactly one
method -- `select`, which returns the node indices the encoder may see. B takes
the pocket, C dilates it by a distance shell, D takes a size-matched patch
somewhere else. Everything upstream of that method, ESM included, is shared.

MODE A -- all residues, with two deviations.
============================================

Mode A is the unablated baseline -- all residues, re-encoded through CLIPZyme's
encoder. Everything about the graph and the features is upstream's. Two things
had to change, and neither can be changed by configuration.

1. No graph cache.
-----------------
`ScreeningEnzymes.load_protein_graph` reads a cached graph and, on any failure,
builds one and `torch.save`s it. That write is unconditional. The cached object
carries `data["receptor"].x`, the per-residue ESM features, so for the whole
pool the cache is 456 GB in fp32 (340 residues x 1280 x 4 bytes x 261,620)
against 420 GB free. The eval is a single pass over each enzyme, so a cache
that is written once and read never costs more than it could possibly save.

Pointing `protein_graphs_dir` at read-only storage is not a workaround: the
`torch.save` sits in an `except` block, so an unwritable path raises through
`__getitem__`, which catches every exception, warns, and returns None. The row
would then be dropped by `ignore_None_collate` -- silently, for every enzyme in
the pool. That is the exact failure mode this project exists to measure, so it
cannot be the thing we rely on.

2. ESM-2 on the GPU.
--------------------
`ScreeningEnzymes.__init__` loads ESM-2 650M with no device, and
`compute_node_embedding` never moves it, so the 650M-parameter forward pass
that produces every node feature runs on the CPU inside the dataloader. At
~440 GFLOP per enzyme that measured 13 s per batch of 32 with the GPU at 0%
utilisation -- 29.5 hours for the pool, against an 8 hour walltime.

Upstream's own `precompute_node_embeddings` does run ESM on CUDA, but this
dataset never calls it, and the cache hook that would feed it is dead:
`create_protein_graph` reads `sample["embedding_path"]`, a key `create_dataset`
never sets, and the resulting KeyError is swallowed by a bare `except`.

So the model is wrapped rather than the function rewritten. `_EsmOnDevice`
holds the model on CUDA and does the device round trip inside `forward`, which
leaves `compute_node_embedding` -- and the arithmetic it performs -- exactly as
published. This requires `num_workers=0`, because CUDA cannot initialise in a
forked dataloader worker; see scripts/eval_mode_a.sbatch.

GPU and CPU matmuls reduce in different orders, so embeddings will agree with
the published ones to roughly six decimal places rather than bit-exactly.
TF32 is disabled explicitly below, because it would cost far more than that.
"""

from __future__ import annotations

import pickle
import zlib

import torch

from clipzyme.datasets.enzyme_screening import ScreeningEnzymes
from clipzyme.utils.protein_utils import compute_graph_edges
from clipzyme.utils.registry import register_object

# The name our config's `dataset_name` refers to. Deliberately distinct from
# upstream's "screening_enzymes", so a config cannot silently get the cached
# behaviour and nothing upstream is shadowed.
DATASET_NAME = "pocketwatch_screening_enzymes"
POCKET_DATASET_NAME = "pocketwatch_pocket_enzymes"
CONTEXT_DATASET_NAME = "pocketwatch_context_enzymes"
RANDOM_DATASET_NAME = "pocketwatch_random_enzymes"

# knn_size as CLIPZyme sets it in create_protein_graph's protein_args. The
# pocket subgraph is rebuilt with the same value, so the only thing that
# differs between modes is which residues are present.
KNN_SIZE = 10

# Mode C dilates the pocket by this many angstroms, measured from each pocket
# residue rather than from the pocket centroid. A substrate tunnel has its
# centroid in empty space, so a radius from the centroid can miss pocket
# residues and reach unrelated surface; dilating per residue makes the pocket
# a subset of the context by construction. Measured over 300 enzymes, 8 A
# gives a median 104 residues against the pocket's 33 and the chain's 326 --
# between the two modes it has to sit between, and near enough to one kNN hop
# (median 108) that the two definitions agree.
CONTEXT_RADIUS = 8.0


def to_cpu(obj):
    """Move every tensor in a model output back to the host.

    The output is a dict whose "representations" value is itself a dict of
    layer index to tensor, so this recurses rather than iterating once.
    """
    if torch.is_tensor(obj):
        return obj.to("cpu")
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    return obj


class _EsmOnDevice(torch.nn.Module):
    """ESM-2 on `device`, taking and returning host tensors.

    `compute_node_embedding` builds its tokens on the CPU, reads
    `model.num_layers`, calls the model with `repr_layers` and
    `return_contacts`, and then slices `out["representations"][33]` without
    moving it anywhere. Presenting the same surface means that function needs
    no changes: it keeps its own assertions, its own layer arithmetic and its
    own slicing, and only the device the matmuls happen on is different.
    """

    def __init__(self, model, device):
        super().__init__()
        self.model = model.to(device)
        self.target_device = device
        # Read off the model directly, before the forward call, so it has to be
        # visible on the wrapper and not only on what it wraps.
        self.num_layers = model.num_layers

    def forward(self, tokens, **kwargs):
        return to_cpu(self.model(tokens.to(self.target_device), **kwargs))


@register_object(DATASET_NAME, "dataset")
class PocketWatchScreeningEnzymes(ScreeningEnzymes):
    """Mode A. Upstream's dataset, uncached, with ESM-2 on the accelerator."""

    def __init__(self, args, split_group) -> None:
        super().__init__(args, split_group)
        if getattr(args, "use_protein_graphs", False) and torch.cuda.is_available():
            # The reproduction test is a per-enzyme cosine against the authors'
            # published embeddings. TF32 would truncate the mantissa to ~10
            # bits and move that cosine for reasons that have nothing to do
            # with whether the pipeline was rebuilt correctly.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            self.esm_model = _EsmOnDevice(self.esm_model, "cuda")

    def load_protein_graph(self, item):
        # No cache read and no cache write. One pass per enzyme, so there is
        # nothing for a cache to amortise.
        return self.create_protein_graph(item)


def pocket_node_indices(data, resnums):
    """`resnums` as validated 0-based node indices.

    Residue numbers are 1-based `auth_seq_id` values, so node index is
    `resnum - 1`. make_pockets.py has already checked per enzyme that the
    structure numbers 1..N with no gaps, which is what makes that subtraction
    valid; the bound is re-checked here because the cost is one comparison and
    the failure would otherwise be a wrong answer rather than an error.
    """
    n_nodes = data["receptor"].pos.shape[0]
    keep = [r - 1 for r in sorted(resnums)]
    if not keep or keep[0] < 0 or keep[-1] >= n_nodes:
        raise ValueError(
            f"pocket residues {min(resnums)}..{max(resnums)} do not fit a "
            f"{n_nodes}-node graph for {data['sample_id']}")
    return keep


def dilate_indices(pos, seed, radius=CONTEXT_RADIUS):
    """Every node within `radius` of any node in `seed`.

    Distances are between alpha carbons, the only atoms these structures hold,
    so this is a CA-CA shell rather than a van der Waals one. The seed is
    always included because a node is within any radius of itself, which is
    what makes mode B's residues a subset of mode C's.
    """
    distance = torch.cdist(pos[seed], pos)
    return torch.nonzero((distance <= radius).any(dim=0)).flatten().tolist()


def random_patch_indices(pos, size, seed):
    """A spatially contiguous patch of `size` nodes, chosen deterministically.

    The control for mode B has to differ from it in position and in nothing
    else. Scattered residues would differ in two ways at once -- location and
    spatial coherence -- and a kNN graph over residues drawn from across the
    chain is a different kind of object from a kNN graph over a pocket, so a
    gap against mode B could not be attributed to location. A patch grown
    around one randomly chosen residue is the size-matched, coherence-matched,
    wrong-place control.

    `seed` is derived from the accession, so an enzyme gets the same patch on
    every run, under any number of dataloader workers, without a shared RNG.
    """
    generator = torch.Generator().manual_seed(seed)
    n_nodes = pos.shape[0]
    start = int(torch.randint(n_nodes, (1,), generator=generator).item())
    distance = torch.norm(pos - pos[start], dim=1)
    return torch.argsort(distance)[:size].sort().values.tolist()


def accession_seed(uniprot_id, base=0):
    """A stable per-enzyme seed. CRC32 so it does not vary across processes."""
    return (zlib.crc32(uniprot_id.encode()) ^ base) & 0xFFFFFFFF


def subset_to_nodes(data, keep, knn_size=KNN_SIZE):
    """Restrict a built protein graph to the 0-based node indices `keep`.

    The subset is taken after `create_protein_graph` has run, which matters for
    two reasons. ESM-2 has already seen the whole sequence, so the kept
    residues carry the features the full-sequence forward produced for them --
    not what ESM would say about a 33-residue fragment. And upstream's
    length-mismatch fallback has already resolved against the full structure,
    so it never fires against a subset. Every mode therefore pays the same ESM
    cost: none of them gets cheaper for seeing less.
    """
    receptor = data["receptor"]
    n_nodes = receptor.pos.shape[0]
    keep = sorted(keep)
    if not keep or keep[0] < 0 or keep[-1] >= n_nodes:
        raise ValueError(
            f"node indices do not fit a {n_nodes}-node graph for "
            f"{data['sample_id']}")
    if len(data.structure_sequence) != n_nodes:
        # Upstream guarantees this by the time the graph is returned: either the
        # sequence matched the node count, or the fallback rebuilt it from the
        # structure. If it ever does not hold, subsetting it by node index
        # would silently misalign the sequence against the nodes.
        raise ValueError(
            f"structure_sequence is {len(data.structure_sequence)} long for a "
            f"{n_nodes}-node graph for {data['sample_id']}")

    index = torch.tensor(keep, dtype=torch.long)
    receptor.pos = receptor.pos[index]
    receptor.x = receptor.x[index]
    receptor.seq = [receptor.seq[i] for i in keep]
    receptor.atom_names = [receptor.atom_names[i] for i in keep]
    data.structure_sequence = "".join(data.structure_sequence[i] for i in keep)

    # Rebuild rather than filter: the old edges index the full protein, and a
    # pocket residue's ten nearest neighbours within the pocket are not its ten
    # nearest within the whole chain.
    data = compute_graph_edges(data, knn_size=knn_size)

    # Upstream returns a graph centred on its own centroid (center_protein is
    # True). Re-centre so the subset keeps that invariant instead of sitting at
    # whatever offset the full protein's centroid left it at.
    center = receptor.pos.mean(dim=0, keepdim=True)
    receptor.pos = receptor.pos - center
    data.center = center
    return data


def subset_to_pocket(data, resnums, knn_size=KNN_SIZE):
    """Mode B's subset: the pocket residues, by residue number."""
    return subset_to_nodes(data, pocket_node_indices(data, resnums), knn_size)


class _PocketIndexedEnzymes(PocketWatchScreeningEnzymes):
    """Shared by every mode that needs the pocket index.

    Modes B, C and D all key off the same residue lists -- B uses them, C
    dilates them, D matches their size -- so they run on the same pool and
    load the same file. Only `select` differs, which is the point: it is the
    one place the modes are allowed to disagree.
    """

    def __init__(self, args, split_group) -> None:
        super().__init__(args, split_group)
        with open(args.pocket_file, "rb") as fh:
            self.pockets = pickle.load(fh)

    @staticmethod
    def add_args(parser) -> None:
        ScreeningEnzymes.add_args(parser)
        parser.add_argument(
            "--pocket_file",
            type=str,
            default=None,
            help="pickle of uniprot id -> pocket residue numbers, as written "
                 "by scripts/make_pockets.py",
        )

    def select(self, data, sample, pocket):
        """The 0-based node indices this mode's encoder may see."""
        raise NotImplementedError

    def create_protein_graph(self, sample):
        data = super().create_protein_graph(sample)
        if data is None:
            return None
        uniprot_id = sample["uniprot_id"]
        pocket = self.pockets.get(uniprot_id)
        if pocket is None:
            # Not a per-sample problem to warn about and skip: it means the
            # index set bound at /home/datasets is the full pool rather than
            # the pocket pool, so every enzyme without a pocket would be
            # dropped silently and the run would quietly change size.
            raise KeyError(
                f"{uniprot_id} has no pocket. The index set must be built from "
                "make_pockets.py's --pool-list, not the full structure set.")
        return subset_to_nodes(data, self.select(data, sample, pocket))


@register_object(POCKET_DATASET_NAME, "dataset")
class PocketWatchPocketEnzymes(_PocketIndexedEnzymes):
    """Mode B. Mode A's dataset, restricted to the pocket residues."""

    def select(self, data, sample, pocket):
        return pocket_node_indices(data, pocket)


@register_object(CONTEXT_DATASET_NAME, "dataset")
class PocketWatchContextEnzymes(_PocketIndexedEnzymes):
    """Mode C. The pocket, dilated by a shell of surrounding residues."""

    @staticmethod
    def add_args(parser) -> None:
        _PocketIndexedEnzymes.add_args(parser)
        parser.add_argument(
            "--context_radius",
            type=float,
            default=CONTEXT_RADIUS,
            help="angstroms from each pocket residue's alpha carbon",
        )

    def select(self, data, sample, pocket):
        return dilate_indices(data["receptor"].pos,
                              pocket_node_indices(data, pocket),
                              getattr(self.args, "context_radius",
                                      CONTEXT_RADIUS))


@register_object(RANDOM_DATASET_NAME, "dataset")
class PocketWatchRandomEnzymes(_PocketIndexedEnzymes):
    """Mode D. A random patch the same size as the pocket, elsewhere.

    The control that makes mode B interpretable. If D loses as much as B does,
    the pocket carries no information its residue count does not already
    explain; if D loses much more, the pocket is privileged. Nothing forces the
    patch to avoid the real pocket -- overlap is part of the distribution being
    sampled, and excluding it would bias the control -- but with a median
    pocket of 33 residues in a 326-residue chain, overlap is small on average.
    """

    @staticmethod
    def add_args(parser) -> None:
        _PocketIndexedEnzymes.add_args(parser)
        parser.add_argument(
            "--random_seed",
            type=int,
            default=0,
            help="mixed into each accession's own seed, so a different value "
                 "redraws every patch reproducibly",
        )

    def select(self, data, sample, pocket):
        return random_patch_indices(
            data["receptor"].pos,
            len(pocket),
            accession_seed(sample["uniprot_id"],
                           getattr(self.args, "random_seed", 0)))
