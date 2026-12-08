"""Tests for the mode A eval prerequisites.

Covers the index builder, the v4 symlink naming, and the config expansion in
the runner. None of it needs clipzyme installed: the runner imports clipzyme
inside the functions that use it, precisely so this file can exercise the rest.

    python3 -m unittest discover -s tests -v      (or: make test)
"""

from __future__ import annotations

import importlib.util
import json
import os
import pathlib
import pickle
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import link_v4_names as lv  # noqa: E402
import make_indexes as mi  # noqa: E402
import run_eval as re_  # noqa: E402

HAS_CLIPZYME = importlib.util.find_spec("clipzyme") is not None

MANIFEST = """\
uniprot_id,status,model_version,n_ca,seq_len,seq_match,error
P00001,ok,6,100,100,1,
P00002,cached,6,,,,
P00003,no_model,6,,,,HTTP 404
P00004,fetch_error,6,,,,HTTP 429 after 6 attempts
P00005,ok,6,120,120,0,
"""


class TestIdsWithStructures(unittest.TestCase):
    def _manifest(self, td):
        path = pathlib.Path(td) / "manifest.csv"
        path.write_text(MANIFEST)
        return str(path)

    def test_only_present_statuses_count(self):
        with tempfile.TemporaryDirectory() as td:
            ids, by_status = mi.ids_with_structures(self._manifest(td))
        self.assertEqual(ids, {"P00001", "P00002", "P00005"})
        self.assertEqual(by_status["no_model"], 1)

    def test_a_dropped_enzyme_is_excluded(self):
        # This set is the membership test CLIPZyme skips on, so an id in here
        # without a file on disk becomes a swallowed exception at load time.
        with tempfile.TemporaryDirectory() as td:
            ids, _ = mi.ids_with_structures(self._manifest(td))
        self.assertNotIn("P00003", ids)
        self.assertNotIn("P00004", ids)

    def test_a_sequence_mismatch_stays_in_the_pool(self):
        # P00005 has seq_match 0. It is reported, not dropped.
        with tempfile.TemporaryDirectory() as td:
            ids, _ = mi.ids_with_structures(self._manifest(td))
        self.assertIn("P00005", ids)


# The published mapping covers more than our pool: P00006 has a sequence but
# never reached the manifest, so a correct run must leave it out.
SEQUENCES = {"P00001": "MA", "P00002": "MAK", "P00003": "MAKV",
             "P00004": "MAKVL", "P00005": "MAKVLI", "P00006": "MAKVLIS"}


class TestMakeIndexesEndToEnd(unittest.TestCase):
    def _fixture(self, td, on_disk=("P00001", "P00002", "P00005"),
                 sequences=SEQUENCES):
        td = pathlib.Path(td)
        (td / "manifest.csv").write_text(MANIFEST)
        structs = td / "structures"
        structs.mkdir()
        for acc in on_disk:
            (structs / f"AF-{acc}-F1-model_v6.cif").write_text("x")
        seqs = td / "uniprot2sequence.p"
        seqs.write_bytes(pickle.dumps(sequences))
        return td, structs, seqs

    def test_writes_four_pickles_and_verifies_disk(self):
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc = mi.main(["--manifest", str(td / "manifest.csv"),
                          "--sequences", str(seqs),
                          "--out-dir", str(td / "datasets"),
                          "--structures-dir", str(structs)])
            self.assertEqual(rc, 0)
            ids = pickle.loads((td / "datasets" / "alphafold_enzymes.p").read_bytes())
            self.assertEqual(ids, {"P00001", "P00002", "P00005"})
            for name in ("quickprot_caches.p", "uniprot2msa_embedding.p"):
                self.assertEqual(
                    pickle.loads((td / "datasets" / name).read_bytes()), {})

    def test_the_dataset_file_is_the_sequences_restricted_to_the_pool(self):
        # set_args hardcodes this filename, and load_dataset assigns it to
        # self.uniprot2sequence. Restricting it to ids with structures is a
        # no-op on the result, since skip_sample drops the rest anyway.
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc = mi.main(["--manifest", str(td / "manifest.csv"),
                          "--sequences", str(seqs),
                          "--out-dir", str(td / "datasets"),
                          "--structures-dir", str(structs)])
            self.assertEqual(rc, 0)
            written = pickle.loads(
                (td / "datasets"
                 / "uniprot2sequence_standard_set_structs.p").read_bytes())
            self.assertEqual(written, {"P00001": "MA", "P00002": "MAK",
                                       "P00005": "MAKVLI"})

    def test_a_manifest_id_with_no_sequence_fails_loudly(self):
        # The manifest was built by walking this mapping, so a gap means the
        # two files came from different runs.
        with tempfile.TemporaryDirectory() as td:
            short = {k: v for k, v in SEQUENCES.items() if k != "P00005"}
            td, structs, seqs = self._fixture(td, sequences=short)
            rc = mi.main(["--manifest", str(td / "manifest.csv"),
                          "--sequences", str(seqs),
                          "--out-dir", str(td / "datasets"),
                          "--structures-dir", str(structs)])
            self.assertEqual(rc, 1)

    def test_limit_takes_a_stable_subset(self):
        # Sorted, so the smoke run covers the same enzymes every time.
        with tempfile.TemporaryDirectory() as td:
            td, _, seqs = self._fixture(td)
            rc = mi.main(["--manifest", str(td / "manifest.csv"),
                          "--sequences", str(seqs),
                          "--out-dir", str(td / "datasets-smoke"),
                          "--limit", "2"])
            self.assertEqual(rc, 0)
            ids = pickle.loads(
                (td / "datasets-smoke" / "alphafold_enzymes.p").read_bytes())
            self.assertEqual(ids, {"P00001", "P00002"})
            written = pickle.loads(
                (td / "datasets-smoke"
                 / "uniprot2sequence_standard_set_structs.p").read_bytes())
            self.assertEqual(set(written), {"P00001", "P00002"})

    def test_a_manifest_disagreeing_with_disk_fails_loudly(self):
        # Better a non-zero exit here than a pool that is quietly short.
        with tempfile.TemporaryDirectory() as td:
            td, _, seqs = self._fixture(td, on_disk=())
            rc = mi.main(["--manifest", str(td / "manifest.csv"),
                          "--sequences", str(seqs),
                          "--out-dir", str(td / "datasets"),
                          "--structures-dir", str(td / "structures")])
            self.assertEqual(rc, 1)


class TestV4Naming(unittest.TestCase):
    def test_link_carries_the_version_the_dataset_builds(self):
        # enzyme_screening.py:40 hardcodes v4; our files are v6.
        self.assertEqual(lv.link_name("P00001"), "AF-P00001-F1-model_v4.cif")
        self.assertEqual(lv.source_name("P00001", 6), "AF-P00001-F1-model_v6.cif")

    def test_accession_round_trips(self):
        self.assertEqual(lv.accession_of("AF-P00001-F1-model_v6.cif", 6), "P00001")

    def test_other_files_are_ignored(self):
        for name in ("manifest.csv", "AF-P00001-F1-model_v4.cif", "notes.txt"):
            self.assertIsNone(lv.accession_of(name, 6))


class TestSymlinkFarm(unittest.TestCase):
    def _tree(self, td, accs):
        structs = pathlib.Path(td) / "structures"
        structs.mkdir()
        for acc in accs:
            (structs / f"AF-{acc}-F1-model_v6.cif").write_text("cif")
        return structs, pathlib.Path(td) / "links"

    def test_links_resolve_to_the_real_structure(self):
        with tempfile.TemporaryDirectory() as td:
            structs, links = self._tree(td, ["P00001", "P00002"])
            self.assertEqual(lv.main(["--structures-dir", str(structs),
                                      "--link-dir", str(links)]), 0)
            link = links / "AF-P00001-F1-model_v4.cif"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.read_text(), "cif")

    def test_links_are_relative_so_the_tree_can_move(self):
        with tempfile.TemporaryDirectory() as td:
            structs, links = self._tree(td, ["P00001"])
            lv.main(["--structures-dir", str(structs), "--link-dir", str(links)])
            target = os.readlink(links / "AF-P00001-F1-model_v4.cif")
            self.assertFalse(os.path.isabs(target))

    def test_rerunning_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            structs, links = self._tree(td, ["P00001", "P00002"])
            lv.main(["--structures-dir", str(structs), "--link-dir", str(links)])
            lv.main(["--structures-dir", str(structs), "--link-dir", str(links)])
            self.assertEqual(len(list(links.iterdir())), 2)

    def test_an_empty_structures_dir_fails(self):
        with tempfile.TemporaryDirectory() as td:
            structs, links = self._tree(td, [])
            self.assertEqual(lv.main(["--structures-dir", str(structs),
                                      "--link-dir", str(links)]), 1)


class TestConfigExpansion(unittest.TestCase):
    def test_expands_nested_values(self):
        os.environ["PW_TEST_ROOT"] = "/data"
        got = re_.expand({"a": ["${PW_TEST_ROOT}/x"], "b": 4, "c": True})
        self.assertEqual(got, {"a": ["/data/x"], "b": 4, "c": True})

    def test_an_unset_variable_is_an_error_not_a_literal(self):
        # Left unexpanded, this becomes a directory literally named '${...}'
        # and the run fails much later, somewhere less obvious.
        os.environ.pop("PW_DEFINITELY_UNSET", None)
        with self.assertRaises(SystemExit) as cm:
            re_.expand("${PW_DEFINITELY_UNSET}/x")
        self.assertIn("PW_DEFINITELY_UNSET", str(cm.exception))


class TestModeAConfig(unittest.TestCase):
    """The config is the reproduction's contract; these are its load-bearing values."""

    @classmethod
    def setUpClass(cls):
        cls.hp = json.loads((ROOT / "configs" / "eval_mode_a.json").read_text())[
            "cartesian_hyperparams"]

    def test_it_does_not_run_upstreams_caching_dataset(self):
        # "screening_enzymes" is the registered name of the class that writes
        # a graph cache on every miss. Pointing at it would quietly reinstate
        # the 456 GB of writes the subclass exists to avoid.
        self.assertNotEqual(self.hp["dataset_name"], ["screening_enzymes"])

    @unittest.skipUnless(HAS_CLIPZYME, "clipzyme not installed; runs inside the image")
    def test_the_dataset_name_matches_the_registered_subclass(self):
        sys.path.insert(0, str(ROOT))
        from pocketwatch.datasets import DATASET_NAME
        self.assertEqual(self.hp["dataset_name"], [DATASET_NAME])

    def test_nothing_is_trained(self):
        self.assertEqual(self.hp["train"], [False])
        self.assertEqual(self.hp["from_checkpoint"], [True])

    def test_hiddens_are_saved(self):
        # The hidden representations are the whole output; without this the
        # job burns its GPU hours and leaves nothing behind.
        self.assertEqual(self.hp["save_hiddens"], [True])
        self.assertEqual(self.hp["eval_on_train_multigpu"], [True])

    def test_published_model_settings_are_untouched(self):
        # Changing any of these would make a mismatch with the paper
        # uninterpretable.
        self.assertEqual(self.hp["max_protein_length"], [650])
        self.assertEqual(self.hp["egcl_layers"], [6])
        self.assertEqual(self.hp["pool_type"], ["sum"])
        self.assertEqual(self.hp["protein_dim"], [1280])
        self.assertEqual(self.hp["protein_encoder"], ["egnn_sparse_network"])
        self.assertEqual(self.hp["use_protein_graphs"], [True])
        self.assertEqual(self.hp["use_protein_msa"], [False])

    def test_every_path_is_an_environment_placeholder(self):
        # A site path committed here is a path that breaks for everyone else.
        for key in ("checkpoint_path", "esm_dir", "protein_structures_dir",
                    "protein_graphs_dir", "inference_dir", "checkpoint_dir"):
            self.assertTrue(self.hp[key][0].startswith("${PW_"),
                            f"{key} = {self.hp[key][0]}")

    def test_config_names_no_site(self):
        text = (ROOT / "configs" / "eval_mode_a.json").read_text().lower()
        for leak in ("tufts", "dplott", "kaplan", "/cluster/"):
            self.assertNotIn(leak, text)


class TestRunnerIsInvokable(unittest.TestCase):
    def test_help_exits_zero(self):
        rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_eval.py"),
                             "--help"], capture_output=True)
        self.assertEqual(rc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
