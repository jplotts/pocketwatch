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
        DATASET_NAME,
        KNN_SIZE,
        POCKET_DATASET_NAME,
        PocketWatchPocketEnzymes,
        PocketWatchScreeningEnzymes,
        _EsmOnDevice,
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
