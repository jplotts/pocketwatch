"""Tests for the mode comparison.

The metrics, the relevance construction and the chance baseline are all pure
numpy, so they run everywhere. Only the embedding loaders need torch.
"""

import unittest

import numpy as np

from scripts.compare_modes import (
    bootstrap_ci,
    chance_hit_rate,
    metrics_from_ranks,
    parse_mode,
    ranks_of,
    relevant_sets,
    uniprot_to_ecs,
)


class TestParseMode(unittest.TestCase):
    def test_splits_on_the_first_equals(self):
        self.assertEqual(parse_mode("A=/a=b/c"), ("A", "/a=b/c"))

    def test_a_missing_name_or_path_is_an_error(self):
        for bad in ("A", "=/path", "A="):
            with self.assertRaises(ValueError):
                parse_mode(bad)


class TestUniprotToEcs(unittest.TestCase):
    def test_inverts_the_mapping(self):
        u2ec = uniprot_to_ecs({"1.1.1.1": ["P1", "P2"], "2.2.2.2": ["P2"]})
        self.assertEqual(u2ec["P1"], frozenset({"1.1.1.1"}))
        self.assertEqual(u2ec["P2"], frozenset({"1.1.1.1", "2.2.2.2"}))

    def test_an_empty_member_list_contributes_nothing(self):
        self.assertEqual(uniprot_to_ecs({"1.1.1.1": []}), {})


class TestRelevantSets(unittest.TestCase):
    def test_members_of_an_ec_are_relevant_to_each_other(self):
        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"}),
                "P3": frozenset({"F"})}
        rel = relevant_sets(["P1", "P2", "P3"], u2ec)
        self.assertEqual(rel[0].tolist(), [1])
        self.assertEqual(rel[1].tolist(), [0])
        # P3 is alone in its EC, so it has no neighbour and cannot be a query.
        self.assertNotIn(2, rel)

    def test_a_query_is_never_relevant_to_itself(self):
        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"})}
        rel = relevant_sets(["P1", "P2"], u2ec)
        self.assertNotIn(0, rel[0].tolist())

    def test_sharing_any_ec_is_enough(self):
        u2ec = {"P1": frozenset({"E", "F"}), "P2": frozenset({"F"})}
        rel = relevant_sets(["P1", "P2"], u2ec)
        self.assertEqual(rel[0].tolist(), [1])

    def test_an_enzyme_with_no_label_is_absent(self):
        rel = relevant_sets(["P1", "P2"], {"P1": frozenset({"E"})})
        self.assertEqual(rel, {})


class TestRanksOf(unittest.TestCase):
    def test_the_best_relevant_item_ranks_first_when_it_scores_highest(self):
        # index 0 is the query (self-similarity 1.0), index 1 is relevant and
        # the highest-scoring other row.
        sim = np.array([1.0, 0.9, 0.5, 0.1])
        self.assertEqual(ranks_of(sim, np.array([1]), 0).tolist(), [1])

    def test_the_query_itself_is_not_counted_as_a_competitor(self):
        # Without removing the query, everything would be pushed down by one.
        sim = np.array([1.0, 0.4, 0.9, 0.5])
        self.assertEqual(ranks_of(sim, np.array([1]), 0).tolist(), [3])

    def test_several_relevant_items_get_their_own_ranks(self):
        sim = np.array([1.0, 0.9, 0.8, 0.7])
        self.assertEqual(sorted(ranks_of(sim, np.array([1, 3]), 0).tolist()),
                         [1, 3])

    def test_a_relevant_item_last_ranks_last(self):
        sim = np.array([1.0, 0.9, 0.8, 0.1])
        self.assertEqual(ranks_of(sim, np.array([3]), 0).tolist(), [3])


class TestMetricsFromRanks(unittest.TestCase):
    def test_a_perfect_ranking_scores_one(self):
        m = metrics_from_ranks([1, 2, 3], ks=(1, 10))
        self.assertEqual(m["reciprocal_rank"], 1.0)
        self.assertEqual(m["average_precision"], 1.0)
        self.assertEqual(m["hit@1"], 1.0)

    def test_reciprocal_rank_uses_the_first_relevant_item(self):
        m = metrics_from_ranks([4, 2], ks=(1,))
        self.assertEqual(m["first_rank"], 2)
        self.assertEqual(m["reciprocal_rank"], 0.5)

    def test_hit_at_k_is_a_threshold_on_the_first_rank(self):
        m = metrics_from_ranks([11], ks=(1, 10, 100))
        self.assertEqual((m["hit@1"], m["hit@10"], m["hit@100"]),
                         (0.0, 0.0, 1.0))

    def test_average_precision_rewards_ranking_both_items_high(self):
        high = metrics_from_ranks([1, 2])["average_precision"]
        low = metrics_from_ranks([1, 100])["average_precision"]
        self.assertGreater(high, low)

    def test_order_of_the_input_does_not_matter(self):
        self.assertEqual(metrics_from_ranks([5, 1, 3]),
                         metrics_from_ranks([1, 3, 5]))


class TestChanceHitRate(unittest.TestCase):
    def test_one_relevant_item_in_a_pool_of_two_is_certain_at_k_one(self):
        # The query is excluded, so the one other candidate is relevant.
        self.assertAlmostEqual(chance_hit_rate(1, 2, 1), 1.0)

    def test_chance_rises_with_k(self):
        a = chance_hit_rate(1, 1000, 1)
        b = chance_hit_rate(1, 1000, 10)
        self.assertLess(a, b)

    def test_chance_rises_with_the_relevant_count(self):
        self.assertLess(chance_hit_rate(1, 1000, 10),
                        chance_hit_rate(50, 1000, 10))

    def test_a_k_covering_the_pool_is_certain(self):
        self.assertEqual(chance_hit_rate(1, 10, 10), 1.0)

    def test_it_is_far_below_one_for_a_realistic_pool(self):
        # 3 relevant items among 100k candidates: hit@10 by luck is ~0.0003.
        self.assertLess(chance_hit_rate(3, 100_000, 10), 0.001)


class TestBootstrapCi(unittest.TestCase):
    def test_a_constant_difference_has_a_degenerate_interval(self):
        low, high = bootstrap_ci([0.5] * 50, iters=200, seed=0)
        self.assertAlmostEqual(low, 0.5)
        self.assertAlmostEqual(high, 0.5)

    def test_an_interval_around_zero_straddles_zero(self):
        deltas = [0.1, -0.1] * 100
        low, high = bootstrap_ci(deltas, iters=500, seed=0)
        self.assertLessEqual(low, 0.0)
        self.assertGreaterEqual(high, 0.0)

    def test_a_clear_difference_excludes_zero(self):
        rng = np.random.default_rng(0)
        deltas = rng.normal(0.5, 0.05, 500)
        low, high = bootstrap_ci(deltas, iters=500, seed=0)
        self.assertGreater(low, 0.0)

    def test_it_is_reproducible_for_a_seed(self):
        self.assertEqual(bootstrap_ci([0.1, 0.3, -0.2], iters=100, seed=7),
                         bootstrap_ci([0.1, 0.3, -0.2], iters=100, seed=7))

    def test_no_differences_is_not_a_crash(self):
        low, high = bootstrap_ci([], iters=10)
        self.assertNotEqual(low, low)   # nan


class TestEndToEndRanking(unittest.TestCase):
    """A tiny synthetic pool where the right answer is known by construction."""

    def _pool(self):
        # Four enzymes, two EC groups. Mode "good" embeds each group together;
        # mode "bad" interleaves them.
        accessions = ["P1", "P2", "P3", "P4"]
        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"}),
                "P3": frozenset({"F"}), "P4": frozenset({"F"})}
        good = np.array([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]])
        bad = np.array([[1.0, 0.0], [0.0, 1.0], [0.99, 0.01], [0.01, 0.99]])
        normalise = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
        return accessions, u2ec, normalise(good), normalise(bad)

    def test_the_grouping_embedding_wins(self):
        from scripts.compare_modes import score_mode

        accessions, u2ec, good, bad = self._pool()
        relevant = relevant_sets(accessions, u2ec)
        queries = sorted(relevant)
        good_rows = score_mode(good, queries, relevant, ks=(1,))
        bad_rows = score_mode(bad, queries, relevant, ks=(1,))
        good_map = np.mean([r["average_precision"] for r in good_rows])
        bad_map = np.mean([r["average_precision"] for r in bad_rows])
        self.assertEqual(good_map, 1.0)
        self.assertLess(bad_map, good_map)

    def test_every_query_is_scored(self):
        from scripts.compare_modes import score_mode

        accessions, u2ec, good, _bad = self._pool()
        relevant = relevant_sets(accessions, u2ec)
        queries = sorted(relevant)
        self.assertEqual(len(queries), 4)
        self.assertEqual(len(score_mode(good, queries, relevant, ks=(1,))), 4)


if __name__ == "__main__":
    unittest.main()


class TestQueryable(unittest.TestCase):
    def test_only_enzymes_with_an_ec_neighbour_are_queryable(self):
        from scripts.compare_modes import queryable

        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"}),
                "P3": frozenset({"F"})}
        self.assertEqual(queryable(["P1", "P2", "P3"], u2ec), [0, 1])

    def test_an_unlabelled_enzyme_is_not_queryable(self):
        from scripts.compare_modes import queryable

        self.assertEqual(queryable(["P1", "P2"], {"P1": frozenset({"E"})}), [])

    def test_it_agrees_with_the_relevance_sets_it_replaces(self):
        # queryable is the cheap pre-filter; it must select exactly the indices
        # for which a relevance set would have been non-empty.
        from scripts.compare_modes import queryable

        u2ec = {"P1": frozenset({"E", "G"}), "P2": frozenset({"E"}),
                "P3": frozenset({"F"}), "P4": frozenset({"G"})}
        accessions = ["P1", "P2", "P3", "P4"]
        self.assertEqual(queryable(accessions, u2ec),
                         sorted(relevant_sets(accessions, u2ec)))


class TestRelevantSetsOnly(unittest.TestCase):
    def test_only_restricts_which_sets_are_built(self):
        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"})}
        rel = relevant_sets(["P1", "P2"], u2ec, only=[1])
        self.assertEqual(sorted(rel), [1])
        self.assertEqual(rel[1].tolist(), [0])

    def test_restricting_does_not_change_the_contents(self):
        u2ec = {"P1": frozenset({"E"}), "P2": frozenset({"E"}),
                "P3": frozenset({"E"})}
        accessions = ["P1", "P2", "P3"]
        full = relevant_sets(accessions, u2ec)
        subset = relevant_sets(accessions, u2ec, only=[0])
        self.assertEqual(full[0].tolist(), subset[0].tolist())
