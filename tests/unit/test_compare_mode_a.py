"""Tests for the mode A / published-embedding comparison.

The reporting and the filename handling are pure and always run. Anything that
reads an embedding needs torch, which lives in the image rather than here, so
those are skipped locally and exercised on the cluster.
"""

import importlib.util
import os
import pathlib
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))

import compare_mode_a as cmp_a  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestAccessionOf(unittest.TestCase):
    def test_the_main_py_naming(self):
        self.assertEqual(cmp_a.accession_of("P12345.hiddens"), "P12345")

    def test_the_screening_naming(self):
        # Upstream's screen.py path writes sample_<id>.protein.pt.
        self.assertEqual(cmp_a.accession_of("sample_P12345.protein.pt"), "P12345")

    def test_a_full_path_is_accepted(self):
        self.assertEqual(
            cmp_a.accession_of("/a/b/inference/clipzyme_model/Q9Y6K1.hiddens"),
            "Q9Y6K1")


class TestFindHiddens(unittest.TestCase):
    def test_walks_recursively_and_sorts(self):
        with tempfile.TemporaryDirectory() as td:
            deep = pathlib.Path(td) / "clipzyme_model" / "standard_set"
            deep.mkdir(parents=True)
            for acc in ("P00002", "P00001"):
                (deep / f"{acc}.hiddens").write_bytes(b"")
            (deep / "notes.txt").write_text("ignored")
            found = cmp_a.find_hiddens(td)
        self.assertEqual([a for a, _ in found], ["P00001", "P00002"])

    def test_an_empty_tree_finds_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(cmp_a.find_hiddens(td), [])


class TestSummarise(unittest.TestCase):
    def test_empty_is_empty(self):
        self.assertEqual(cmp_a.summarise([]), {})

    def test_reports_the_tail_not_just_the_average(self):
        # A pool that agrees everywhere except a handful is the case this is
        # built to catch, so the mean must not be the only number reported.
        cosines = [1.0] * 99 + [0.1]
        stats = cmp_a.summarise(cosines)
        self.assertEqual(stats["n"], 100)
        self.assertAlmostEqual(stats["min"], 0.1)
        self.assertAlmostEqual(stats["median"], 1.0)
        self.assertEqual(stats["below"][0.9], 1)

    def test_counts_are_strictly_below(self):
        stats = cmp_a.summarise([0.99, 0.995])
        self.assertEqual(stats["below"][0.99], 0)
        self.assertEqual(stats["below"][0.999], 2)


@unittest.skipUnless(HAS_TORCH, "torch lives in the image")
class TestLoadReference(unittest.TestCase):
    """The published file ships columnar, not keyed by accession."""

    def _write(self, td, obj):
        path = os.path.join(td, "ref.p")
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)
        return path

    def test_columnar_is_zipped_back_into_a_mapping(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {"uniprot_ids": ["P1", "P2"],
                                    "protein_hiddens": torch.tensor(
                                        [[1.0, 0.0], [0.0, 1.0]])})
            ref = cmp_a.load_reference(path, torch)
        self.assertEqual(sorted(ref), ["P1", "P2"])
        self.assertEqual(ref["P2"].tolist(), [0.0, 1.0])

    def test_the_key_names_are_not_assumed(self):
        # Keyed off shapes, so a differently-named column still loads.
        import torch
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {"accessions": ["P1"],
                                    "x": torch.tensor([[1.0, 0.0]])})
            self.assertEqual(list(cmp_a.load_reference(path, torch)), ["P1"])

    def test_a_per_id_mapping_is_passed_through(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            obj = {f"P{i:05d}": torch.zeros(4) for i in range(100)}
            ref = cmp_a.load_reference(self._write(td, obj), torch)
        self.assertEqual(len(ref), 100)

    def test_misaligned_columns_are_an_error(self):
        import torch
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {"ids": ["P1", "P2"],
                                    "h": torch.zeros(3, 2)})
            with self.assertRaises(ValueError):
                cmp_a.load_reference(path, torch)

    def test_an_unrecognised_layout_names_what_it_found(self):
        # The error has to be enough to identify the real layout in one run.
        import torch
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, {"a": 1, "b": "two"})
            with self.assertRaises(ValueError) as cm:
                cmp_a.load_reference(path, torch)
        self.assertIn("'a'", str(cm.exception))


@unittest.skipUnless(HAS_TORCH, "torch lives in the image")
class TestAgainstRealTensors(unittest.TestCase):
    def _fixture(self, td, ours, reference):
        import torch
        td = pathlib.Path(td)
        hid = td / "inference" / "clipzyme_model"
        hid.mkdir(parents=True)
        for acc, vec in ours.items():
            with open(hid / f"{acc}.hiddens", "wb") as fh:
                pickle.dump({"hidden": torch.tensor(vec)}, fh)
        ref = td / "clipzyme_screening_set.p"
        with open(ref, "wb") as fh:
            pickle.dump({k: torch.tensor(v) for k, v in reference.items()}, fh)
        return str(hid), str(ref)

    def test_identical_embeddings_score_one(self):
        with tempfile.TemporaryDirectory() as td:
            vec = [0.6, 0.8, 0.0]
            hid, ref = self._fixture(td, {"P1": vec}, {"P1": vec})
            out = os.path.join(td, "cmp.csv")
            rc = cmp_a.main(["--hiddens-dir", hid, "--reference", ref,
                             "--out", out, "--min-cosine", "0.999"])
            self.assertEqual(rc, 0)
            with open(out) as fh:
                body = fh.read()
            self.assertIn("P1,1.0", body)

    def test_a_disagreeing_enzyme_fails_the_gate(self):
        with tempfile.TemporaryDirectory() as td:
            hid, ref = self._fixture(td, {"P1": [1.0, 0.0]}, {"P1": [0.0, 1.0]})
            rc = cmp_a.main(["--hiddens-dir", hid, "--reference", ref,
                             "--min-cosine", "0.99"])
            self.assertEqual(rc, 1)

    def test_no_gate_means_report_only(self):
        # Without a pre-registered tolerance the script describes, not judges.
        with tempfile.TemporaryDirectory() as td:
            hid, ref = self._fixture(td, {"P1": [1.0, 0.0]}, {"P1": [0.0, 1.0]})
            self.assertEqual(
                cmp_a.main(["--hiddens-dir", hid, "--reference", ref]), 0)

    def test_no_overlap_is_an_error_not_a_pass(self):
        with tempfile.TemporaryDirectory() as td:
            hid, ref = self._fixture(td, {"P1": [1.0, 0.0]}, {"P2": [1.0, 0.0]})
            rc = cmp_a.main(["--hiddens-dir", hid, "--reference", ref])
            self.assertEqual(rc, 1)

    def test_a_width_mismatch_stops_rather_than_scoring(self):
        with tempfile.TemporaryDirectory() as td:
            hid, ref = self._fixture(td, {"P1": [1.0, 0.0]}, {"P1": [1.0, 0.0, 0.0]})
            rc = cmp_a.main(["--hiddens-dir", hid, "--reference", ref])
            self.assertEqual(rc, 1)

    def test_an_unreadable_embedding_raises_rather_than_guessing(self):
        import torch
        with self.assertRaises(ValueError):
            cmp_a.as_vector({"a": torch.tensor([1.0]), "b": torch.tensor([2.0])},
                            torch)


if __name__ == "__main__":
    unittest.main()
