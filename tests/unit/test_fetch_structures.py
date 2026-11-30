"""Tests for the structure fetcher.

The pure functions run anywhere. The mmCIF round trip needs Biopython and so
skips off the cluster, where the image provides it.

    python3 -m unittest discover -s tests -v      (or: make test)
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import time
import unittest
import unittest.mock
import urllib.error

SCRIPTS = pathlib.Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import fetch_structures as fs  # noqa: E402

HAS_BIO = importlib.util.find_spec("Bio") is not None

# Two residues, with non-CA atoms that must not survive the filter.
MINIMAL_CIF = """\
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
ATOM 1 N N   MET A 1 1.000 2.000 3.000 1.00 50.0 1 A
ATOM 2 C CA  MET A 1 4.000 5.000 6.000 1.00 50.0 1 A
ATOM 3 C CB  MET A 1 7.000 8.000 9.000 1.00 50.0 1 A
ATOM 4 C CA  GLY A 2 10.000 11.000 12.000 1.00 50.0 2 A
ATOM 5 O O   GLY A 2 13.000 14.000 15.000 1.00 50.0 2 A
"""


class TestUrlsAndNames(unittest.TestCase):
    def test_url_carries_the_version(self):
        self.assertEqual(
            fs.afdb_url("P69905", 6),
            "https://alphafold.ebi.ac.uk/files/AF-P69905-F1-model_v6.cif",
        )

    def test_filename_records_the_true_version(self):
        # Not v4: CLIPZyme hardcodes that suffix, but the file on disk must say
        # what it actually is, or provenance is lost.
        self.assertEqual(fs.output_name("P69905", 6), "AF-P69905-F1-model_v6.cif")

    def test_user_agent_leaks_nothing(self):
        for leak in ("@", "dplott", "tufts", "kaplan"):
            self.assertNotIn(leak, fs.USER_AGENT.lower())


class TestFailureClassification(unittest.TestCase):
    def test_404_is_permanent(self):
        # Retrying a 404 forever is how a fetch job burns its walltime.
        self.assertEqual(fs.classify_http_error(404), "no_model")

    def test_server_errors_are_retryable(self):
        for code in (500, 502, 503, 429):
            self.assertEqual(fs.classify_http_error(code), "fetch_error")


class TestSequenceConversion(unittest.TestCase):
    def test_converts_known_residues(self):
        self.assertEqual(fs.three_to_one(["MET", "GLY", "ALA"]), "MGA")

    def test_case_insensitive(self):
        self.assertEqual(fs.three_to_one(["met", "Gly"]), "MG")

    def test_unknown_becomes_x_rather_than_raising(self):
        self.assertEqual(fs.three_to_one(["MET", "FOO"]), "MX")


class TestSummarise(unittest.TestCase):
    def _rows(self, **by_status):
        rows = []
        for status, n in by_status.items():
            rows.extend({"status": status} for _ in range(n))
        return rows

    def test_pool_counts_ok_and_cached(self):
        s = fs.summarise(self._rows(ok=3, cached=2, no_model=1))
        self.assertEqual(s["pool"], 5)
        self.assertEqual(s["requested"], 6)

    def test_every_drop_reason_counts_as_dropped(self):
        s = fs.summarise(self._rows(ok=90, no_model=5, fetch_error=3, parse_failed=2))
        self.assertEqual(s["dropped"], 10)
        self.assertAlmostEqual(s["drop_fraction"], 0.10)

    def test_mismatches_are_counted_but_not_dropped(self):
        # A structure that disagrees with its sequence stays in the pool and is
        # reported; silently dropping it would hide the problem.
        rows = [{"status": "ok", "seq_match": 1}, {"status": "ok", "seq_match": 0}]
        s = fs.summarise(rows)
        self.assertEqual(s["seq_mismatched"], 1)
        self.assertEqual(s["dropped"], 0)

    def test_empty_run_does_not_divide_by_zero(self):
        self.assertEqual(fs.summarise([])["drop_fraction"], 0.0)

    def test_cached_rows_are_not_counted_as_compared(self):
        # A cached structure was never re-parsed, so it has no verdict. Without
        # this denominator a mismatch count of 0 reads as a claim about the
        # whole pool rather than about the handful fetched this run.
        rows = [{"status": "cached", "seq_match": ""},
                {"status": "cached", "seq_match": ""},
                {"status": "ok", "seq_match": 1},
                {"status": "ok", "seq_match": 0}]
        s = fs.summarise(rows)
        self.assertEqual(s["pool"], 4)
        self.assertEqual(s["seq_compared"], 2)
        self.assertEqual(s["seq_mismatched"], 1)


class TestRetryAfterParsing(unittest.TestCase):
    def test_delta_seconds_is_honoured(self):
        self.assertEqual(fs.retry_after_seconds("30"), 30)
        self.assertEqual(fs.retry_after_seconds(" 5 "), 5)

    def test_unusable_values_fall_back(self):
        # An HTTP-date is legal but unparsed here. Treating what we cannot
        # read as "retry now" is how an unpaced run gets throttled harder.
        for value in (None, "", "soon", "Wed, 21 Oct 2026 07:28:00 GMT", "-1"):
            self.assertIsNone(fs.retry_after_seconds(value))


class TestRetryDelay(unittest.TestCase):
    def test_delay_doubles_per_attempt(self):
        delays = [fs.retry_delay(a, base=2.0) for a in range(4)]
        self.assertEqual(delays, [2.0, 4.0, 8.0, 16.0])

    def test_server_instruction_wins_over_backoff(self):
        self.assertEqual(fs.retry_delay(3, retry_after="7", base=2.0), 7.0)

    def test_delay_is_capped(self):
        # Without a cap, attempt 10 would be a 34-minute sleep inside an
        # 8-hour job.
        self.assertEqual(fs.retry_delay(10, base=2.0, cap=120.0), 120.0)

    def test_a_long_retry_after_is_also_capped(self):
        self.assertEqual(fs.retry_delay(0, retry_after="99999", cap=120.0), 120.0)

    def test_jitter_stays_within_bounds(self):
        for _ in range(50):
            d = fs.retry_delay(0, base=10.0, jitter=0.25)
            self.assertGreaterEqual(d, 10.0)
            self.assertLessEqual(d, 12.5)


class TestIsRetryable(unittest.TestCase):
    def test_throttling_is_retryable(self):
        # The status this whole mechanism exists for.
        self.assertTrue(fs.is_retryable(429))

    def test_server_errors_are_retryable(self):
        for code in (500, 502, 503):
            self.assertTrue(fs.is_retryable(code))

    def test_client_errors_are_not(self):
        for code in (400, 403, 404):
            self.assertFalse(fs.is_retryable(code))


def _http_error(code, retry_after=None):
    import email.message
    hdrs = email.message.Message()
    if retry_after is not None:
        hdrs["Retry-After"] = retry_after
    return urllib.error.HTTPError("u", code, "msg", hdrs, None)


class _FakeResponse:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class TestDownloadRetries(unittest.TestCase):
    """The behaviour that replaces losing 256,004 accessions to HTTP 429."""

    def setUp(self):
        self.slept = []

    def _run(self, outcomes, retries=5):
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req)
            outcome = outcomes[len(calls) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return _FakeResponse(outcome)

        with unittest.mock.patch.object(fs.urllib.request, "urlopen", fake_urlopen):
            result = fs.download_one("P69905", 6, 1.0, retries=retries,
                                     sleeper=self.slept.append)
        return result, len(calls)

    def test_throttled_then_served(self):
        (body, status, error), calls = self._run([_http_error(429), b"cif"])
        self.assertEqual((body, status), (b"cif", "ok"))
        self.assertEqual(calls, 2)
        self.assertEqual(len(self.slept), 1)

    def test_retry_after_header_sets_the_wait(self):
        self._run([_http_error(429, retry_after="11"), b"cif"])
        # Jitter is additive, so the server's number is the floor.
        self.assertGreaterEqual(self.slept[0], 11.0)
        self.assertLessEqual(self.slept[0], 11.0 * 1.25)

    def test_a_404_is_not_retried(self):
        (body, status, error), calls = self._run([_http_error(404), b"cif"])
        self.assertEqual(status, "no_model")
        self.assertEqual(calls, 1)
        self.assertEqual(self.slept, [])

    def test_exhausted_retries_report_the_attempt_count(self):
        (body, status, error), calls = self._run([_http_error(429)] * 3, retries=2)
        self.assertIsNone(body)
        self.assertEqual(status, "fetch_error")
        self.assertIn("3 attempts", error)
        self.assertEqual(calls, 3)

    def test_network_errors_are_retried_too(self):
        (body, status, _), calls = self._run(
            [urllib.error.URLError("reset"), b"cif"])
        self.assertEqual((body, status), (b"cif", "ok"))
        self.assertEqual(calls, 2)


class TestPacing(unittest.TestCase):
    def test_pace_waits_out_the_interval(self):
        fs._LAST_REQUEST[0] = time.monotonic()
        start = time.monotonic()
        fs._pace(0.05)
        self.assertGreaterEqual(time.monotonic() - start, 0.05)

    def test_pace_is_a_no_op_when_unset(self):
        start = time.monotonic()
        fs._pace(0.0)
        self.assertLess(time.monotonic() - start, 0.02)


class TestWorkerPlumbing(unittest.TestCase):
    def test_task_function_is_picklable(self):
        # ProcessPoolExecutor pickles the callable; a lambda would raise here,
        # which is the regression this guards.
        import pickle
        self.assertTrue(pickle.dumps(fs._fetch_task))

    def test_existing_file_is_reported_cached_without_network(self):
        # The resume path: a killed job must not refetch what is on disk.
        with tempfile.TemporaryDirectory() as td:
            acc = "P69905"
            (pathlib.Path(td) / fs.output_name(acc, 6)).write_text("not empty")
            row = fs.fetch_one(acc, None, td, 6, 5.0)
            self.assertEqual(row["status"], "cached")

    def test_empty_file_is_not_treated_as_cached(self):
        # A zero-byte file is a truncated write, not a usable structure. This
        # calls out to the network, so only the non-'cached' verdict matters.
        with tempfile.TemporaryDirectory() as td:
            acc = "P69905"
            (pathlib.Path(td) / fs.output_name(acc, 6)).write_text("")
            row = fs.fetch_one(acc, None, td, 6, 0.001)  # 1 ms: fails fast
            self.assertNotEqual(row["status"], "cached")


@unittest.skipUnless(HAS_BIO, "Biopython not installed; runs inside the image")
class TestCaOnlyRoundTrip(unittest.TestCase):
    """The written file must be re-readable by the same parser upstream uses."""

    def test_keeps_only_ca_and_preserves_coordinates(self):
        import Bio.PDB

        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src.cif"
            dst = pathlib.Path(td) / "dst.cif"
            src.write_text(MINIMAL_CIF)

            n_ca, resnames = fs.ca_only_mmcif(str(src), str(dst), "test")
            self.assertEqual(n_ca, 2)
            self.assertEqual(resnames, ["MET", "GLY"])

            # Re-parse exactly as clipzyme/utils/protein_utils.py does.
            structure = Bio.PDB.MMCIFParser(QUIET=True).get_structure("test", str(dst))
            atoms = [a for a in structure.get_atoms()]
            self.assertEqual([a.get_name() for a in atoms], ["CA", "CA"])
            self.assertAlmostEqual(atoms[0].get_coord()[0], 4.0, places=3)
            self.assertAlmostEqual(atoms[1].get_coord()[2], 12.0, places=3)

    def test_structure_without_ca_is_an_error(self):
        with tempfile.TemporaryDirectory() as td:
            src = pathlib.Path(td) / "src.cif"
            dst = pathlib.Path(td) / "dst.cif"
            src.write_text("\n".join(
                line for line in MINIMAL_CIF.splitlines() if " CA " not in line
            ) + "\n")
            with self.assertRaises(ValueError):
                fs.ca_only_mmcif(str(src), str(dst), "test")


if __name__ == "__main__":
    unittest.main()
