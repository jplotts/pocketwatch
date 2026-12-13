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


class TestRestrictTo(unittest.TestCase):
    """The pocket pool is an index set, so restricting it is the whole mechanism."""

    def _fixture(self, td, sequences=SEQUENCES):
        td = pathlib.Path(td)
        (td / "manifest.csv").write_text(MANIFEST)
        structs = td / "structures"
        structs.mkdir()
        for acc in ("P00001", "P00002", "P00005"):
            (structs / f"AF-{acc}-F1-model_v6.cif").write_text("x")
        seqs = td / "uniprot2sequence.p"
        seqs.write_bytes(pickle.dumps(sequences))
        return td, structs, seqs

    def _run(self, td, structs, seqs, keep, extra=()):
        pool = td / "pool.txt"
        pool.write_text("\n".join(keep) + "\n")
        rc = mi.main(["--manifest", str(td / "manifest.csv"),
                      "--sequences", str(seqs),
                      "--out-dir", str(td / "datasets"),
                      "--structures-dir", str(structs),
                      "--restrict-to", str(pool), *extra])
        return rc, td / "datasets"

    def test_the_pool_becomes_the_restriction(self):
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc, out = self._run(td, structs, seqs, ["P00001", "P00005"])
            self.assertEqual(rc, 0)
            ids = pickle.loads((out / "alphafold_enzymes.p").read_bytes())
            self.assertEqual(ids, {"P00001", "P00005"})

    def test_the_dataset_file_shrinks_with_the_pool(self):
        # alphafold_enzymes.p decides the pool, but the sequences file has to
        # follow it or the two disagree about what the run contains.
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            _rc, out = self._run(td, structs, seqs, ["P00001"])
            dataset = pickle.loads(
                (out / "uniprot2sequence_standard_set_structs.p").read_bytes())
            self.assertEqual(sorted(dataset), ["P00001"])

    def test_an_accession_not_in_the_manifest_fails_loudly(self):
        # A pocket list built against a different structure set would otherwise
        # silently produce a pool smaller than either input.
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc, _out = self._run(td, structs, seqs, ["P00001", "P99999"])
            self.assertEqual(rc, 1)

    def test_an_accession_without_a_structure_fails_loudly(self):
        # P00003 is in the manifest as no_model, so it is not in the pool.
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc, _out = self._run(td, structs, seqs, ["P00003"])
            self.assertEqual(rc, 1)

    def test_blank_lines_are_ignored(self):
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc, out = self._run(td, structs, seqs, ["P00001", "", "  ", "P00002"])
            self.assertEqual(rc, 0)
            ids = pickle.loads((out / "alphafold_enzymes.p").read_bytes())
            self.assertEqual(ids, {"P00001", "P00002"})

    def test_restriction_composes_with_limit(self):
        with tempfile.TemporaryDirectory() as td:
            td, structs, seqs = self._fixture(td)
            rc, out = self._run(td, structs, seqs,
                                ["P00001", "P00002", "P00005"],
                                extra=["--limit", "2"])
            self.assertEqual(rc, 0)
            ids = pickle.loads((out / "alphafold_enzymes.p").read_bytes())
            self.assertEqual(ids, {"P00001", "P00002"})


class TestModeBConfig(unittest.TestCase):
    """Mode B must differ from mode A in the mode, and in nothing else."""

    @classmethod
    def setUpClass(cls):
        cls.a = json.loads((ROOT / "configs" / "eval_mode_a.json").read_text())
        cls.b = json.loads((ROOT / "configs" / "eval_mode_b.json").read_text())

    def test_only_the_mode_differs(self):
        # This is the ablation's central claim: the two runs are the same run
        # except for which residues the encoder sees. Anything else drifting
        # between the configs makes the comparison mean something else.
        ah = self.a["cartesian_hyperparams"]
        bh = self.b["cartesian_hyperparams"]
        differing = {k for k in set(ah) | set(bh) if ah.get(k) != bh.get(k)}
        self.assertEqual(differing, {"dataset_name", "logger_tags", "pocket_file"})

    def test_everything_outside_the_hyperparams_is_identical(self):
        self.assertEqual({k: v for k, v in self.a.items()
                          if k != "cartesian_hyperparams"},
                         {k: v for k, v in self.b.items()
                          if k != "cartesian_hyperparams"})

    def test_the_pocket_file_is_a_site_free_path(self):
        self.assertEqual(self.b["cartesian_hyperparams"]["pocket_file"],
                         ["${PW_POCKETS}"])

    def test_mode_a_does_not_take_a_pocket_file(self):
        # Mode A's dataset never registers --pocket_file, so a stray key here
        # would make argparse reject the run outright.
        self.assertNotIn("pocket_file", self.a["cartesian_hyperparams"])

    @unittest.skipUnless(HAS_CLIPZYME, "clipzyme not installed; runs inside the image")
    def test_the_dataset_name_matches_the_registered_subclass(self):
        sys.path.insert(0, str(ROOT))
        from pocketwatch.datasets import POCKET_DATASET_NAME
        self.assertEqual(self.b["cartesian_hyperparams"]["dataset_name"],
                         [POCKET_DATASET_NAME])


class TestModeCAndDConfigs(unittest.TestCase):
    """Every ablation must differ from A only in the mode and its parameter."""

    @classmethod
    def setUpClass(cls):
        load = lambda n: json.loads(
            (ROOT / "configs" / f"eval_mode_{n}.json").read_text())
        cls.configs = {n: load(n) for n in "abcd"}

    def _differing(self, other):
        a = self.configs["a"]["cartesian_hyperparams"]
        b = self.configs[other]["cartesian_hyperparams"]
        return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}

    def test_mode_c_adds_only_its_radius(self):
        self.assertEqual(self._differing("c"),
                         {"dataset_name", "logger_tags", "pocket_file",
                          "context_radius"})

    def test_mode_d_adds_only_its_seed(self):
        self.assertEqual(self._differing("d"),
                         {"dataset_name", "logger_tags", "pocket_file",
                          "random_seed"})

    def test_the_four_modes_have_four_distinct_datasets(self):
        names = {tuple(c["cartesian_hyperparams"]["dataset_name"])
                 for c in self.configs.values()}
        self.assertEqual(len(names), 4)

    def test_the_context_radius_is_the_measured_one(self):
        # 8 A gave a median 104 residues against the pocket's 33 and the
        # chain's 326, which is the "between B and A" the mode requires.
        self.assertEqual(
            self.configs["c"]["cartesian_hyperparams"]["context_radius"], [8.0])

    def test_everything_outside_the_hyperparams_is_identical(self):
        outside = [{k: v for k, v in c.items() if k != "cartesian_hyperparams"}
                   for c in self.configs.values()]
        for other in outside[1:]:
            self.assertEqual(outside[0], other)

    def test_the_ablations_share_one_pocket_file(self):
        for mode in "bcd":
            self.assertEqual(
                self.configs[mode]["cartesian_hyperparams"]["pocket_file"],
                ["${PW_POCKETS}"])

    def test_nothing_is_trained_in_any_mode(self):
        for mode, config in self.configs.items():
            hp = config["cartesian_hyperparams"]
            self.assertEqual(hp["train"], [False], mode)
            self.assertEqual(hp["from_checkpoint"], [True], mode)
            self.assertEqual(hp["save_hiddens"], [True], mode)

    @unittest.skipUnless(HAS_CLIPZYME, "clipzyme not installed; runs inside the image")
    def test_the_dataset_names_match_the_registered_subclasses(self):
        sys.path.insert(0, str(ROOT))
        from pocketwatch.datasets import (
            CONTEXT_DATASET_NAME,
            RANDOM_DATASET_NAME,
        )
        self.assertEqual(
            self.configs["c"]["cartesian_hyperparams"]["dataset_name"],
            [CONTEXT_DATASET_NAME])
        self.assertEqual(
            self.configs["d"]["cartesian_hyperparams"]["dataset_name"],
            [RANDOM_DATASET_NAME])
