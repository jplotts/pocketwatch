"""Tests for the Swiss-Prot bulk structure stage.

The pure functions run anywhere. The member round trip needs Biopython and so
skips off the cluster, where the image provides it.

    python3 -m unittest discover -s tests -v      (or: make test)
"""

from __future__ import annotations

import gzip
import importlib.util
import pathlib
import pickle
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
# The mmCIF fixture is shared rather than copied, so the two stages are always
# tested against the same input.
sys.path.insert(0, str(HERE.parent))

import fetch_bulk as fb  # noqa: E402
from test_fetch_structures import MINIMAL_CIF  # noqa: E402

HAS_BIO = importlib.util.find_spec("Bio") is not None


class TestBulkUrl(unittest.TestCase):
    def test_url_carries_the_version(self):
        self.assertEqual(
            fb.bulk_url(6),
            "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
            "swissprot_cif_v6.tar",
        )


class TestMemberNames(unittest.TestCase):
    def test_extracts_the_accession(self):
        self.assertEqual(
            fb.accession_from_member("AF-P69905-F1-model_v6.cif.gz"), "P69905")

    def test_ignores_a_leading_directory(self):
        self.assertEqual(
            fb.accession_from_member("./AF-P69905-F1-model_v6.cif.gz"), "P69905")

    def test_rejects_fragments_past_the_first(self):
        # AFDB fragments proteins over 2,700 residues; CLIPZyme truncates at
        # 650, so a second fragment is never the structure we want.
        self.assertIsNone(fb.accession_from_member("AF-Q8WZ42-F2-model_v6.cif.gz"))

    def test_rejects_pdb_members(self):
        self.assertIsNone(fb.accession_from_member("AF-P69905-F1-model_v6.pdb.gz"))

    def test_rejects_unrelated_names(self):
        for name in ("README.txt", "", "AF-model_v6.cif.gz"):
            self.assertIsNone(fb.accession_from_member(name))


class TestSummariseBulk(unittest.TestCase):
    def _rows(self, **by_status):
        rows = []
        for status, n in by_status.items():
            rows.extend({"status": status} for _ in range(n))
        return rows

    def test_coverage_counts_ok_and_cached(self):
        s = fb.summarise_bulk(self._rows(ok=60, cached=20, absent=20), 100)
        self.assertEqual(s["pool"], 80)
        self.assertAlmostEqual(s["coverage"], 0.80)

    def test_absent_is_not_a_parse_failure(self):
        # Absent means TrEMBL, which the per-file stage still has to fetch. It
        # must not look like breakage, or the gate trips on a normal run.
        s = fb.summarise_bulk(self._rows(ok=10, absent=90), 100)
        self.assertEqual(s["absent"], 90)
        self.assertEqual(s["parse_failed"], 0)

    def test_mismatches_are_counted(self):
        rows = [{"status": "ok", "seq_match": 1}, {"status": "ok", "seq_match": 0}]
        self.assertEqual(fb.summarise_bulk(rows, 2)["seq_mismatched"], 1)

    def test_empty_run_does_not_divide_by_zero(self):
        self.assertEqual(fb.summarise_bulk([], 0)["coverage"], 0.0)


class TestWorkerPlumbing(unittest.TestCase):
    def test_task_function_is_picklable(self):
        # ProcessPoolExecutor pickles the callable; a lambda would raise here.
        self.assertTrue(pickle.dumps(fb._filter_task))

    def test_manifest_columns_match_the_other_stage(self):
        # The two manifests describe one pool, so the columns must not drift.
        import fetch_structures as fs
        with tempfile.TemporaryDirectory() as td:
            row = fb.filter_member("P69905", b"not gzip", None, td, 6)
        self.assertEqual(sorted(row), sorted(fs.MANIFEST_FIELDS))

    def test_a_corrupt_member_is_recorded_not_raised(self):
        with tempfile.TemporaryDirectory() as td:
            row = fb.filter_member("P69905", b"not gzip", None, td, 6)
        self.assertEqual(row["status"], "parse_failed")
        # The row has to name what went wrong, or a bad archive is untraceable.
        self.assertIn("BadGzipFile", row["error"])


class TestTempFileLocation(unittest.TestCase):
    def test_intermediate_is_written_to_tmp_dir_not_out_dir(self):
        # The decompressed mmCIF must land on node-local disk. Pointing
        # tmp_dir somewhere unusable is how we prove it is honoured at all:
        # if the intermediate were still going to out_dir this would pass.
        with tempfile.TemporaryDirectory() as td:
            row = fb.filter_member("P69905", gzip.compress(b"data"), None, td, 6,
                                   tmp_dir=str(pathlib.Path(td) / "nonexistent"))
            self.assertEqual(row["status"], "parse_failed")
            self.assertIn("FileNotFoundError", row["error"])


class TestLocalArchiveIsSeekable(unittest.TestCase):
    """Only ~262k of the archive's ~570k members are ours; the rest are skipped."""

    def _archive(self, path, accs):
        import io as _io
        import tarfile as _tarfile
        with _tarfile.open(path, "w") as tar:
            for acc in accs:
                blob = gzip.compress(b"x")
                info = _tarfile.TarInfo(f"AF-{acc}-F1-model_v6.cif.gz")
                info.size = len(blob)
                tar.addfile(info, _io.BytesIO(blob))

    def test_members_can_be_read_out_of_order(self):
        # Random access is what lets a local archive seek past members we do
        # not want rather than read them; a stream cannot do this.
        with tempfile.TemporaryDirectory() as td:
            path = str(pathlib.Path(td) / "a.tar")
            self._archive(path, ["P00001", "P00002", "P00003"])
            tar, label = fb.open_tar_stream(None, path, 10.0)
            with tar:
                self.assertEqual(label, path)
                last = tar.getmember("AF-P00003-F1-model_v6.cif.gz")
                first = tar.getmember("AF-P00001-F1-model_v6.cif.gz")
                self.assertEqual(gzip.decompress(tar.extractfile(last).read()), b"x")
                self.assertEqual(gzip.decompress(tar.extractfile(first).read()), b"x")


@unittest.skipUnless(HAS_BIO, "Biopython not installed; runs inside the image")
class TestMemberRoundTrip(unittest.TestCase):
    def test_gzipped_member_becomes_a_ca_only_file(self):
        import fetch_structures as fs

        with tempfile.TemporaryDirectory() as td:
            blob = gzip.compress(MINIMAL_CIF.encode())
            row = fb.filter_member("P69905", blob, "MG", td, 6)
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["n_ca"], 2)
            # The fixture's two CA residues are MET, GLY, so the sequence the
            # structure implies is 'MG' and the comparison must agree.
            self.assertEqual(row["seq_match"], 1)
            self.assertTrue(
                (pathlib.Path(td) / fs.output_name("P69905", 6)).stat().st_size > 0)

    def test_sequence_mismatch_is_flagged_but_still_written(self):
        import fetch_structures as fs

        with tempfile.TemporaryDirectory() as td:
            blob = gzip.compress(MINIMAL_CIF.encode())
            row = fb.filter_member("P69905", blob, "MA", td, 6)
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["seq_match"], 0)
            self.assertTrue(
                (pathlib.Path(td) / fs.output_name("P69905", 6)).exists())

    def test_no_temporary_files_are_left_behind(self):
        with tempfile.TemporaryDirectory() as td:
            fb.filter_member("P69905", gzip.compress(MINIMAL_CIF.encode()),
                             None, td, 6)
            self.assertEqual(list(pathlib.Path(td).glob("*.part")), [])


if __name__ == "__main__":
    unittest.main()
