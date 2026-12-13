"""Tests for the mode A deviations from upstream, and the mode B subset.

Importing pocketwatch.datasets pulls in clipzyme, which lives in the image, so
these are skipped locally and run in the container. None of them needs a GPU:
the device wrapper is exercised with device="cpu", which proves the plumbing --
that compute_node_embedding's surface is preserved and that what comes back is
on the host -- without asserting anything about CUDA itself.
"""

import importlib.util
import unittest

HAS_CLIPZYME = importlib.util.find_spec("clipzyme") is not None

if HAS_CLIPZYME:
    import torch

    from clipzyme.utils.protein_utils import compute_graph_edges

    from pocketwatch.datasets import (
        CONTEXT_DATASET_NAME,
        CONTEXT_RADIUS,
        DATASET_NAME,
        KNN_SIZE,
        POCKET_DATASET_NAME,
        RANDOM_DATASET_NAME,
        PocketWatchContextEnzymes,
        PocketWatchPocketEnzymes,
        PocketWatchRandomEnzymes,
        PocketWatchScreeningEnzymes,
        _EsmOnDevice,
        accession_seed,
        dilate_indices,
        pocket_node_indices,
        random_patch_indices,
        subset_to_nodes,
        subset_to_pocket,
        to_cpu,
    )


class _FakeEsm(torch.nn.Module if HAS_CLIPZYME else object):
    """Stands in for ESM-2, with the surface compute_node_embedding uses."""

    num_layers = 33

    def __init__(self):
        super().__init__()
        self.seen = {}

    def forward(self, tokens, repr_layers=None, return_contacts=False):
        self.seen = {"repr_layers": repr_layers, "return_contacts": return_contacts,
                     "device": tokens.device.type}
        return {
            "representations": {33: torch.zeros(1, tokens.shape[1], 4)},
            "logits": torch.zeros(1, tokens.shape[1], 33),
        }


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestToCpu(unittest.TestCase):
    def test_recurses_into_the_representations_dict(self):
        # The model output nests one dict inside another, so a single pass
        # would leave the tensors that matter untouched.
        out = to_cpu({"representations": {33: torch.zeros(2)}, "n": 5})
        self.assertEqual(out["representations"][33].device.type, "cpu")
        self.assertEqual(out["n"], 5)

    def test_non_tensors_pass_through(self):
        self.assertEqual(to_cpu("a string"), "a string")


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestEsmOnDevice(unittest.TestCase):
    def test_num_layers_is_visible_on_the_wrapper(self):
        # compute_node_embedding reads model.num_layers before it calls the
        # model, both in an assert and to normalise repr_layers.
        self.assertEqual(_EsmOnDevice(_FakeEsm(), "cpu").num_layers, 33)

    def test_keyword_arguments_reach_the_model(self):
        inner = _FakeEsm()
        wrapped = _EsmOnDevice(inner, "cpu")
        wrapped(torch.zeros(1, 7, dtype=torch.long),
                repr_layers=[33], return_contacts=False)
        self.assertEqual(inner.seen["repr_layers"], [33])
        self.assertIs(inner.seen["return_contacts"], False)

    def test_the_output_is_shaped_as_the_caller_expects(self):
        # compute_node_embedding does out["representations"][33][0, 1:n+1].
        wrapped = _EsmOnDevice(_FakeEsm(), "cpu")
        out = wrapped(torch.zeros(1, 7, dtype=torch.long), repr_layers=[33])
        self.assertIn("representations", out)
        self.assertEqual(out["representations"][33].device.type, "cpu")
        self.assertEqual(out["representations"][33].shape, (1, 7, 4))

    def test_eval_propagates_to_the_wrapped_model(self):
        # compute_node_embedding calls model.eval() on whatever it is handed.
        inner = _FakeEsm()
        wrapped = _EsmOnDevice(inner, "cpu")
        wrapped.eval()
        self.assertFalse(inner.training)


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestRegistration(unittest.TestCase):
    def test_the_name_is_registered_and_not_upstreams(self):
        from clipzyme.utils.registry import get_object

        self.assertIs(get_object(DATASET_NAME, "dataset"),
                      PocketWatchScreeningEnzymes)
        self.assertIsNot(get_object("screening_enzymes", "dataset"),
                         PocketWatchScreeningEnzymes)

    def test_the_cache_write_is_gone(self):
        # load_protein_graph must not be upstream's, which torch.saves a 456 GB
        # cache we have neither the space for nor a second pass to amortise.
        from clipzyme.datasets.enzyme_screening import ScreeningEnzymes

        self.assertIsNot(PocketWatchScreeningEnzymes.load_protein_graph,
                         ScreeningEnzymes.load_protein_graph)

    def test_create_protein_graph_is_inherited_untouched(self):
        # The graph itself, and the features on it, stay upstream's.
        from clipzyme.datasets.enzyme_screening import ScreeningEnzymes

        self.assertIs(PocketWatchScreeningEnzymes.create_protein_graph,
                      ScreeningEnzymes.create_protein_graph)


if __name__ == "__main__":
    unittest.main()


def _graph(n_nodes=30, sample_id="P00001"):
    """A protein graph shaped like the one create_protein_graph returns."""
    from torch_geometric.data import HeteroData

    data = HeteroData()
    data["sample_id"] = sample_id
    # One node per residue, spread along x so kNN is predictable, and features
    # that identify their own row so subsetting can be checked by value.
    data["receptor"].pos = torch.stack([
        torch.tensor([float(i), 0.0, 0.0]) for i in range(n_nodes)])
    data["receptor"].x = torch.arange(n_nodes, dtype=torch.float).unsqueeze(1).repeat(1, 4)
    data["receptor"].seq = ["MET"] * n_nodes
    data["receptor"].atom_names = ["CA"] * n_nodes
    data.structure_sequence = "A" * n_nodes
    data = compute_graph_edges(data, knn_size=KNN_SIZE)
    center = data["receptor"].pos.mean(dim=0, keepdim=True)
    data["receptor"].pos = data["receptor"].pos - center
    data.center = center
    return data


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestSubsetToPocket(unittest.TestCase):
    def test_every_node_array_shrinks_together(self):
        pocket = list(range(1, 13))
        data = subset_to_pocket(_graph(), pocket)
        self.assertEqual(data["receptor"].pos.shape[0], 12)
        self.assertEqual(data["receptor"].x.shape[0], 12)
        self.assertEqual(len(data["receptor"].seq), 12)
        self.assertEqual(len(data["receptor"].atom_names), 12)
        self.assertEqual(len(data.structure_sequence), 12)

    def test_the_rows_kept_are_resnum_minus_one(self):
        # x[i] carries the value i, so the kept rows name themselves.
        data = subset_to_pocket(_graph(), [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27])
        self.assertEqual([int(v) for v in data["receptor"].x[:, 0]],
                         [4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26])

    def test_string_sorted_input_is_still_ordered_numerically(self):
        # subset_to_pocket sorts, so an unordered list cannot scramble the rows.
        data = subset_to_pocket(_graph(), [12, 3, 7, 1, 9, 5, 11, 2, 4, 6, 8, 10])
        self.assertEqual([int(v) for v in data["receptor"].x[:, 0]], list(range(12)))

    def test_edges_are_rebuilt_within_the_subset(self):
        data = subset_to_pocket(_graph(), list(range(1, 13)))
        edge_index = data["receptor", "contact", "receptor"].edge_index
        # load_protein_graph asserts exactly this before handing the graph on.
        self.assertLess(int(edge_index.max()), data["receptor"].pos.shape[0])

    def test_edges_are_not_the_full_protein_edges(self):
        full = _graph()
        before = full["receptor", "contact", "receptor"].edge_index.shape[1]
        data = subset_to_pocket(full, list(range(1, 13)))
        after = data["receptor", "contact", "receptor"].edge_index.shape[1]
        self.assertNotEqual(before, after)

    def test_the_subset_is_recentred(self):
        # Upstream returns a centred graph; the subset keeps that invariant
        # rather than sitting at the full protein's offset.
        data = subset_to_pocket(_graph(), list(range(1, 13)))
        self.assertTrue(torch.allclose(data["receptor"].pos.mean(dim=0),
                                       torch.zeros(3), atol=1e-5))

    def test_a_residue_past_the_last_node_raises(self):
        with self.assertRaises(ValueError):
            subset_to_pocket(_graph(n_nodes=20), list(range(1, 12)) + [21])

    def test_a_sequence_that_does_not_match_the_nodes_raises(self):
        data = _graph()
        data.structure_sequence = "A" * 5
        with self.assertRaises(ValueError):
            subset_to_pocket(data, list(range(1, 13)))


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestPocketDataset(unittest.TestCase):
    def test_it_is_registered_under_its_own_name(self):
        from clipzyme.utils.registry import get_object

        self.assertIs(get_object(POCKET_DATASET_NAME, "dataset"),
                      PocketWatchPocketEnzymes)
        self.assertIsNot(POCKET_DATASET_NAME, DATASET_NAME)

    def test_it_inherits_mode_a(self):
        # The ESM-on-GPU wrapper and the uncached load_protein_graph both have
        # to apply to mode B as well, or the modes differ by more than scope.
        self.assertTrue(issubclass(PocketWatchPocketEnzymes,
                                   PocketWatchScreeningEnzymes))

    def test_add_args_keeps_upstreams_args_and_adds_the_pocket_file(self):
        import argparse

        parser = argparse.ArgumentParser()
        PocketWatchPocketEnzymes.add_args(parser)
        flags = {a.dest for a in parser._actions}
        self.assertIn("pocket_file", flags)
        self.assertIn("use_protein_graphs", flags)

    def test_an_enzyme_with_no_pocket_raises_rather_than_being_skipped(self):
        from unittest import mock

        dataset = object.__new__(PocketWatchPocketEnzymes)
        dataset.pockets = {}
        with mock.patch.object(PocketWatchScreeningEnzymes, "create_protein_graph",
                               return_value=_graph()):
            with self.assertRaises(KeyError):
                dataset.create_protein_graph({"uniprot_id": "P00001"})

    def test_a_graph_upstream_could_not_build_stays_none(self):
        from unittest import mock

        dataset = object.__new__(PocketWatchPocketEnzymes)
        dataset.pockets = {"P00001": list(range(1, 13))}
        with mock.patch.object(PocketWatchScreeningEnzymes, "create_protein_graph",
                               return_value=None):
            self.assertIsNone(dataset.create_protein_graph({"uniprot_id": "P00001"}))


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestDilateIndices(unittest.TestCase):
    """Mode C: the pocket plus a distance shell."""

    def _line(self, n=30, spacing=1.0):
        # Residues on a line 1 A apart, so the shell is exactly countable.
        return torch.stack([torch.tensor([i * spacing, 0.0, 0.0])
                            for i in range(n)])

    def test_the_seed_is_always_included(self):
        # A node is within any radius of itself, which is what makes mode B's
        # residues a subset of mode C's.
        pos = self._line()
        self.assertEqual(dilate_indices(pos, [10], radius=0.0), [10])

    def test_the_shell_reaches_exactly_the_radius(self):
        pos = self._line()
        self.assertEqual(dilate_indices(pos, [10], radius=2.0),
                         [8, 9, 10, 11, 12])

    def test_a_bigger_radius_never_loses_a_residue(self):
        pos = self._line()
        small = set(dilate_indices(pos, [10], radius=2.0))
        large = set(dilate_indices(pos, [10], radius=5.0))
        self.assertTrue(small.issubset(large))

    def test_it_dilates_from_every_seed_not_the_centroid(self):
        # Two seeds at opposite ends: dilating from the centroid would return
        # the middle of the chain and miss the seeds entirely.
        pos = self._line()
        got = set(dilate_indices(pos, [0, 29], radius=1.0))
        self.assertEqual(got, {0, 1, 28, 29})

    def test_the_result_is_sorted_and_unique(self):
        pos = self._line()
        got = dilate_indices(pos, [5, 6], radius=2.0)
        self.assertEqual(got, sorted(set(got)))

    def test_the_default_radius_is_the_documented_one(self):
        self.assertEqual(CONTEXT_RADIUS, 8.0)


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestRandomPatchIndices(unittest.TestCase):
    """Mode D: a size-matched patch somewhere else."""

    def _line(self, n=50):
        return torch.stack([torch.tensor([float(i), 0.0, 0.0])
                            for i in range(n)])

    def test_the_size_matches_the_pocket(self):
        pos = self._line()
        for size in (1, 11, 33):
            self.assertEqual(len(random_patch_indices(pos, size, seed=1)), size)

    def test_the_patch_is_spatially_contiguous(self):
        # Grown as the k nearest to one node, so on a line the indices are a
        # consecutive run. A scattered draw would differ from the pocket in
        # coherence as well as position, and the control would not isolate
        # position.
        pos = self._line()
        got = random_patch_indices(pos, 10, seed=3)
        self.assertEqual(got, list(range(got[0], got[0] + 10)))

    def test_the_same_seed_gives_the_same_patch(self):
        pos = self._line()
        self.assertEqual(random_patch_indices(pos, 10, seed=7),
                         random_patch_indices(pos, 10, seed=7))

    def test_different_seeds_give_different_patches(self):
        pos = self._line(200)
        patches = {tuple(random_patch_indices(pos, 10, seed=s))
                   for s in range(20)}
        self.assertGreater(len(patches), 1)

    def test_the_result_is_sorted(self):
        pos = self._line()
        got = random_patch_indices(pos, 12, seed=5)
        self.assertEqual(got, sorted(got))

    def test_a_patch_as_big_as_the_chain_is_the_whole_chain(self):
        pos = self._line(20)
        self.assertEqual(random_patch_indices(pos, 20, seed=1), list(range(20)))


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestAccessionSeed(unittest.TestCase):
    def test_it_is_stable_for_an_accession(self):
        self.assertEqual(accession_seed("P00001"), accession_seed("P00001"))

    def test_different_accessions_differ(self):
        self.assertNotEqual(accession_seed("P00001"), accession_seed("P00002"))

    def test_the_base_changes_every_draw(self):
        self.assertNotEqual(accession_seed("P00001", 0),
                            accession_seed("P00001", 1))

    def test_it_fits_a_torch_generator_seed(self):
        self.assertGreaterEqual(accession_seed("P00001", 12345), 0)
        self.assertLess(accession_seed("P00001", 12345), 2 ** 32)


@unittest.skipUnless(HAS_CLIPZYME, "clipzyme lives in the image")
class TestModeSelection(unittest.TestCase):
    """The three ablations differ in `select` and in nothing else."""

    POCKET = list(range(5, 17))        # 12 residues, 1-based

    def _dataset(self, cls, **attrs):
        from types import SimpleNamespace

        dataset = object.__new__(cls)
        dataset.pockets = {"P00001": self.POCKET}
        dataset.args = SimpleNamespace(**attrs)
        return dataset

    def test_mode_b_selects_exactly_the_pocket(self):
        data = _graph()
        dataset = self._dataset(PocketWatchPocketEnzymes)
        got = dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET)
        self.assertEqual(sorted(got), [r - 1 for r in self.POCKET])

    def test_mode_c_contains_the_pocket_and_more(self):
        data = _graph()
        dataset = self._dataset(PocketWatchContextEnzymes, context_radius=3.0)
        got = set(dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET))
        self.assertTrue({r - 1 for r in self.POCKET}.issubset(got))
        self.assertGreater(len(got), len(self.POCKET))

    def test_mode_c_never_exceeds_the_whole_chain(self):
        data = _graph()
        dataset = self._dataset(PocketWatchContextEnzymes, context_radius=1e6)
        got = dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET)
        self.assertEqual(len(got), data["receptor"].pos.shape[0])

    def test_mode_d_matches_the_pocket_size(self):
        data = _graph()
        dataset = self._dataset(PocketWatchRandomEnzymes, random_seed=0)
        got = dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET)
        self.assertEqual(len(got), len(self.POCKET))

    def test_mode_d_is_reproducible_per_accession(self):
        data = _graph()
        dataset = self._dataset(PocketWatchRandomEnzymes, random_seed=0)
        first = dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET)
        second = dataset.select(data, {"uniprot_id": "P00001"}, self.POCKET)
        self.assertEqual(first, second)

    def test_mode_d_differs_between_accessions(self):
        data = _graph(n_nodes=200)
        dataset = self._dataset(PocketWatchRandomEnzymes, random_seed=0)
        patches = {tuple(dataset.select(data, {"uniprot_id": f"P{i:05d}"},
                                        self.POCKET))
                   for i in range(20)}
        self.assertGreater(len(patches), 1)

    def test_all_three_are_registered_distinctly(self):
        from clipzyme.utils.registry import get_object

        names = {POCKET_DATASET_NAME: PocketWatchPocketEnzymes,
                 CONTEXT_DATASET_NAME: PocketWatchContextEnzymes,
                 RANDOM_DATASET_NAME: PocketWatchRandomEnzymes}
        self.assertEqual(len(names), 3)
        for name, cls in names.items():
            self.assertIs(get_object(name, "dataset"), cls)

    def test_c_and_d_keep_the_pocket_file_argument(self):
        import argparse

        for cls in (PocketWatchContextEnzymes, PocketWatchRandomEnzymes):
            parser = argparse.ArgumentParser()
            cls.add_args(parser)
            flags = {a.dest for a in parser._actions}
            self.assertIn("pocket_file", flags)
            self.assertIn("use_protein_graphs", flags)

    def test_subset_to_nodes_rejects_an_out_of_range_index(self):
        data = _graph(n_nodes=20)
        with self.assertRaises(ValueError):
            subset_to_nodes(data, list(range(5, 15)) + [20])

    def test_pocket_node_indices_is_resnum_minus_one(self):
        data = _graph(n_nodes=20)
        self.assertEqual(pocket_node_indices(data, [3, 1, 2]), [0, 1, 2])
