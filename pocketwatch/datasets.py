"""PocketWatch's datasets: CLIPZyme's screening dataset, per mode.

Mode A is upstream's dataset with two unavoidable deviations, documented
below. Mode B subclasses it and restricts the graph to the pocket; see
`PocketWatchPocketEnzymes`.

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

import torch

from clipzyme.datasets.enzyme_screening import ScreeningEnzymes
from clipzyme.utils.protein_utils import compute_graph_edges
from clipzyme.utils.registry import register_object

# The name our config's `dataset_name` refers to. Deliberately distinct from
# upstream's "screening_enzymes", so a config cannot silently get the cached
# behaviour and nothing upstream is shadowed.
DATASET_NAME = "pocketwatch_screening_enzymes"
POCKET_DATASET_NAME = "pocketwatch_pocket_enzymes"

# knn_size as CLIPZyme sets it in create_protein_graph's protein_args. The
# pocket subgraph is rebuilt with the same value, so the only thing that
# differs between modes is which residues are present.
KNN_SIZE = 10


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


def subset_to_pocket(data, resnums, knn_size=KNN_SIZE):
    """Restrict a built protein graph to `resnums`, in place.

    The subset is taken after `create_protein_graph` has run, which matters for
    two reasons. ESM-2 has already seen the whole sequence, so the pocket's
    node features are what the full-sequence forward produced for those
    residues -- not what ESM would say about a 32-residue fragment. And
    upstream's length-mismatch fallback has already resolved against the full
    structure, so it never fires against a subset.

    Residue numbers are 1-based `auth_seq_id` values, so node index is
    `resnum - 1`. make_pockets.py has already checked per enzyme that the
    structure numbers 1..N with no gaps, which is what makes that subtraction
    valid; the bound is re-checked here because the cost is one comparison and
    the failure would otherwise be a wrong answer rather than an error.
    """
    receptor = data["receptor"]
    n_nodes = receptor.pos.shape[0]
    keep = [r - 1 for r in sorted(resnums)]
    if not keep or keep[0] < 0 or keep[-1] >= n_nodes:
        raise ValueError(
            f"pocket residues {min(resnums)}..{max(resnums)} do not fit a "
            f"{n_nodes}-node graph for {data['sample_id']}")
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


@register_object(POCKET_DATASET_NAME, "dataset")
class PocketWatchPocketEnzymes(PocketWatchScreeningEnzymes):
    """Mode B. Mode A's dataset, restricted to the pocket residues."""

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
        return subset_to_pocket(data, pocket)
