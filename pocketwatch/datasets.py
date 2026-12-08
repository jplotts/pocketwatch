"""Mode A dataset: CLIPZyme's own screening dataset, minus the graph cache.

Mode A is the unablated baseline -- all residues, re-encoded through CLIPZyme's
encoder. The only thing that has to change is the caching, and it cannot be
changed by configuration.

`ScreeningEnzymes.load_protein_graph` reads a cached graph and, on any failure,
builds one and `torch.save`s it. That write is unconditional. For the whole
pool the cache is 456 GB in fp32 or 228 GB in fp16, against 420 GB free, and
the eval is a single pass over each enzyme -- so a cache that is written once
and read never costs more than it could possibly save.

Pointing `protein_graphs_dir` at read-only storage is not a workaround: the
`torch.save` sits in an `except` block, so an unwritable path raises through
`__getitem__`, which catches every exception, warns, and returns None. The row
would then be dropped by `ignore_None_collate` -- silently, for every enzyme in
the pool. That is the exact failure mode this project exists to measure, so it
cannot be the thing we rely on.

Overriding the one method is therefore both the smallest change and the only
honest one. `create_protein_graph` is inherited untouched, so the graph itself
is built by upstream's code.
"""

from __future__ import annotations

from clipzyme.datasets.enzyme_screening import ScreeningEnzymes
from clipzyme.utils.registry import register_object

# The name our config's `dataset_name` refers to. Deliberately distinct from
# upstream's "screening_enzymes", so a config cannot silently get the cached
# behaviour and nothing upstream is shadowed.
DATASET_NAME = "pocketwatch_screening_enzymes"


@register_object(DATASET_NAME, "dataset")
class PocketWatchScreeningEnzymes(ScreeningEnzymes):
    """Mode A. Identical to upstream except that graphs are never cached."""

    def load_protein_graph(self, item):
        # No cache read and no cache write. One pass per enzyme, so there is
        # nothing for a cache to amortise.
        return self.create_protein_graph(item)
