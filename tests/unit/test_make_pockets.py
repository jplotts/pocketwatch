"""Tests for the pocket index filter.

All pure: the only thing touching the filesystem is the CSV parser and the
mmCIF residue scan, and `select` takes the structure lookup as a callable so
the three rejection paths can be exercised without any structures at all.
"""

import os
import pickle
import tempfile
import unittest

from scripts.make_pockets import (
    MIN_RESIDUES,
    parse_pocket_info,
    select,
    structure_residues,
    main,
)

# Two rows in EnzymeCAGE's own shape, including its string-sorted ordering.
POCKET_CSV = """UniprotID,pocket_residues
P00001,"11,12,13,14,15,16,17,18,19,110,20"
P00002,"3,1,2"
"""

# CA-only mmCIF, the shape fetch_bulk.py writes.
CIF = """data_P00001
#
loop_
_atom_site.group_PDB
ATOM 1   C CA . MET A ? 1   ? 1.0 2.0 3.0 1.0 50.0 1   A 1
ATOM 2   C CA . SER A ? 2   ? 4.0 5.0 6.0 1.0 50.0 2   A 1
ATOM 3   C CA . LEU A ? 3   ? 7.0 8.0 9.0 1.0 50.0 3   A 1
"""


class TestParsePocketInfo(unittest.TestCase):
    def _csv(self, text=POCKET_CSV):
        fh = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        fh.write(text)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        return fh.name

    def test_values_are_ints_in_numeric_order(self):
        # The shipped lists are string-sorted, so "110" arrives between "19"
        # and "20". Anything ordering the raw strings would get this wrong.
        pockets = parse_pocket_info(self._csv())
        self.assertEqual(pockets["P00001"][-1], 110)
        self.assertEqual(pockets["P00002"], [1, 2, 3])
        self.assertTrue(all(isinstance(v, int) for v in pockets["P00001"]))

    def test_duplicates_collapse(self):
        pockets = parse_pocket_info(self._csv('UniprotID,pocket_residues\nX,"5,5,6"\n'))
        self.assertEqual(pockets["X"], [5, 6])

    def test_empty_list_is_an_empty_pocket_not_a_crash(self):
        pockets = parse_pocket_info(self._csv('UniprotID,pocket_residues\nX,""\n'))
        self.assertEqual(pockets["X"], [])


class TestStructureResidues(unittest.TestCase):
    def test_reads_auth_seq_id_in_file_order(self):
        fh = tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False)
        fh.write(CIF)
        fh.close()
        self.addCleanup(os.unlink, fh.name)
        self.assertEqual(structure_residues(fh.name), [1, 2, 3])


class TestSelect(unittest.TestCase):
    def test_keeps_a_pocket_that_fits(self):
        pocket = list(range(1, MIN_RESIDUES + 1))
        kept, dropped = select({"P1": pocket}, lambda _: list(range(1, 101)))
        self.assertEqual(kept, {"P1": pocket})
        self.assertEqual(sum(dropped.values()), 0)

    def test_drops_below_the_size_floor_without_reading_a_structure(self):
        # Size is checked first, so a small pocket must not cost a file read.
        calls = []

        def residues_of(uniprot_id):
            calls.append(uniprot_id)
            return list(range(1, 101))

        kept, dropped = select({"P1": list(range(1, MIN_RESIDUES))}, residues_of)
        self.assertEqual(kept, {})
        self.assertEqual(dropped["below size floor"], 1)
        self.assertEqual(calls, [])

    def test_drops_when_no_structure_is_held(self):
        kept, dropped = select({"P1": list(range(1, 20))}, lambda _: None)
        self.assertEqual(kept, {})
        self.assertEqual(dropped["no structure"], 1)

    def test_drops_when_numbering_has_a_gap(self):
        # resnum - 1 is only a node index if the structure numbers 1..N.
        kept, dropped = select({"P1": list(range(1, 20))},
                               lambda _: [1, 2, 4, 5] + list(range(6, 101)))
        self.assertEqual(kept, {})
        self.assertEqual(dropped["numbering not 1..N"], 1)

    def test_drops_when_a_residue_is_past_the_last_node(self):
        kept, dropped = select({"P1": list(range(1, 15)) + [500]},
                               lambda _: list(range(1, 101)))
        self.assertEqual(kept, {})
        self.assertEqual(dropped["residue past last node"], 1)

    def test_floor_is_knn_size_plus_one(self):
        # A pocket at the floor has more nodes than knn_graph has neighbours,
        # which is what makes the subgraph a neighbourhood rather than complete.
        self.assertEqual(MIN_RESIDUES, 11)


class TestMakePocketsEndToEnd(unittest.TestCase):
    def _fixture(self, n_residues=40, pocket=None):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d)
        structures = os.path.join(d, "structures")
        os.makedirs(structures)
        pocket = pocket if pocket is not None else list(range(1, 21))
        with open(os.path.join(d, "pocket_info.csv"), "w") as fh:
            fh.write("UniprotID,pocket_residues\n")
            fh.write('P00001,"%s"\n' % ",".join(str(v) for v in pocket))
            fh.write('P00002,"1,2,3"\n')          # below the floor
            fh.write('P00009,"%s"\n' % ",".join(str(v) for v in pocket))  # no file
        lines = ["data_P00001", "#", "loop_", "_atom_site.group_PDB"]
        for i in range(1, n_residues + 1):
            lines.append(
                f"ATOM {i} C CA . MET A ? {i} ? 1.0 2.0 3.0 1.0 50.0 {i} A 1")
        with open(os.path.join(structures, "AF-P00001-F1-model_v6.cif"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        return d, structures

    def _run(self, d, structures, extra=()):
        out = os.path.join(d, "datasets", "pockets.p")
        pool = os.path.join(d, "datasets", "pool.txt")
        code = main(["--pocket-info", os.path.join(d, "pocket_info.csv"),
                     "--structures-dir", structures,
                     "--out", out, "--pool-list", pool, *extra])
        return code, out, pool

    def test_writes_only_the_pockets_that_survive(self):
        d, structures = self._fixture()
        code, out, pool = self._run(d, structures)
        self.assertEqual(code, 0)
        with open(out, "rb") as fh:
            kept = pickle.load(fh)
        self.assertEqual(sorted(kept), ["P00001"])
        self.assertEqual(kept["P00001"], list(range(1, 21)))

    def test_pool_list_is_the_accessions_one_per_line(self):
        d, structures = self._fixture()
        _code, _out, pool = self._run(d, structures)
        self.assertEqual(open(pool).read().split(), ["P00001"])

    def test_pocket_past_the_last_node_is_dropped(self):
        # 20 residues of pocket against a 15-node structure.
        d, structures = self._fixture(n_residues=15, pocket=list(range(1, 21)))
        code, out, _pool = self._run(d, structures)
        self.assertEqual(code, 1)

    def test_min_residues_is_overridable(self):
        d, structures = self._fixture()
        _code, out, _pool = self._run(d, structures, extra=["--min-residues", "3"])
        with open(out, "rb") as fh:
            kept = pickle.load(fh)
        # P00002's three residues now clear the floor, but it has no structure.
        self.assertEqual(sorted(kept), ["P00001"])


if __name__ == "__main__":
    unittest.main()
