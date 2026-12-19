import math
import random
import unittest
from collections import Counter
from itertools import combinations
from statistics import NormalDist

import numpy as np

from yomi_arena.matching import assign_samples, make_plan, priority_pairs
from yomi_arena.rating import fit, rating_order


class MatchTests(unittest.TestCase):
    names = ["a", "b", "c", "d"]
    divisions = ("open", "kanji")

    def test_round_robin_and_assignment(self):
        plan = make_plan(self.names, seed=42, card_size=2)
        pairs = list(combinations(self.names, 2))
        for division in self.divisions:
            actual = [tuple(c["readers"]) for c in plan["cards"] if c["division"] == division]
            self.assertCountEqual(actual, pairs)
        samples = [dict(doc_id=f"{d}/{i}", division=d) for d in self.divisions for i in range(2 * len(pairs))]
        allocated = assign_samples(plan, samples)
        self.assertEqual(allocated, assign_samples(plan, samples))
        self.assertCountEqual([r["doc_id"] for r in allocated], [s["doc_id"] for s in samples])
        for card in plan["cards"]:
            batch = [r for r in allocated if r["card_id"] == card["card_id"]]
            self.assertEqual(len(batch), 2)
            self.assertTrue(all(r["readers"] == card["readers"] and r["division"] == card["division"] for r in batch))
        with self.assertRaises(ValueError):
            assign_samples(plan, samples[:-1])

    def test_each_card_maximizes_determinant_given_all_previous_scores(self):
        candidates = list(combinations(self.names, 2))
        prior = {d: {pair: Counter(left=i + 1, draw=10 * i, right=2) for i, pair in enumerate(order)}
                 for d, order in zip(self.divisions, (candidates, candidates[::-1]))}
        plan = make_plan(self.names, prior, seed=42, cards_per_round=7, min_gain=0.001)
        for division, scores in prior.items():
            ratings, _, _ = fit(self.names, scores)
            info = np.eye(len(self.names)) * 0.25
            per_sample = {}
            for a, b in candidates:
                p = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
                v = np.array([int(n == a) - int(n == b) for n in self.names])
                per_sample[a, b] = p * (1 - p) * np.outer(v, v)
                info += sum(scores[a, b].values()) * per_sample[a, b]
            edges = [tuple(c["readers"]) for c in plan["cards"] if c["division"] == division]
            self.assertEqual(len(edges), 7)
            for pair in edges:
                best = max(np.linalg.det(info + plan["card_size"] * per_sample[e]) for e in candidates)
                info += plan["card_size"] * per_sample[pair]
                self.assertTrue(math.isclose(np.linalg.det(info), best))

    def test_equal_gains_are_reproducible_and_vary_with_the_seed(self):
        draws = {pair: Counter(draw=50) for pair in combinations(self.names, 2)}
        scores = dict.fromkeys(self.divisions, draws)

        def choose(seed):
            plan = make_plan(self.names, scores, seed=seed, cards_per_round=1)
            return tuple(plan["cards"][0]["readers"])

        self.assertEqual(choose(0), choose(0))
        self.assertGreater(len({choose(i) for i in range(5)}), 1)

    def test_card_limit_and_strict_gain_cutoff(self):
        scores = {d: {p: Counter(unjudged=50) for p in combinations(self.names, 2)} for d in self.divisions}
        # 未採点ならどのペアの gain も2。1枚ずつ情報量を更新すると、互いに素な2ペアの後で下がる。
        for limit, size, threshold, expected in [(1, 50, .001, 1), (3, 50, 1.1, 2), (3, 1, 1.1, 3),
                                                 (3, 50, 2, 0)]:
            with self.subTest(limit=limit, size=size, threshold=threshold):
                plan = make_plan(self.names, scores, seed=42, cards_per_round=limit, card_size=size, min_gain=threshold)
                for d in self.divisions:
                    self.assertEqual(sum(c["division"] == d for c in plan["cards"]), expected)

        # 3 構成が全ペアで 333 件ずつ引き分けると、丸め誤差を除き gain はちょうど 0.002。
        names = list("abc")
        draws = {pair: Counter(draw=333) for pair in combinations(names, 2)}
        self.assertFalse(priority_pairs(names, draws, .002, 1, 50, random.Random(0)))

    def test_gain_threshold_depends_on_results_in_each_division_not_card_size(self):
        # 同じ 4 対戦でも、一方が全勝なら gain は約 0.174、全て引き分けなら約 0.222。
        stats = {"kanji": {("a", "b"): Counter(left=4)}, "open": {("a", "b"): Counter(draw=4)}}
        for size in (25, 100):
            with self.subTest(size=size):
                cards = make_plan(["a", "b"], stats, seed=42, card_size=size, min_gain=.2)["cards"]
                self.assertEqual([c["division"] for c in cards], ["open"])

    def test_disconnected_results_can_schedule_more_games_without_publishing_a_rank(self):
        pairs = {("a", "b"): Counter(unjudged=50), ("a", "c"): Counter(unjudged=50),
                 ("b", "c"): Counter(draw=50)}
        self.assertFalse(fit(["a", "b", "c"], pairs)[0])
        plan = make_plan(["a", "b", "c"], {d: pairs for d in self.divisions}, seed=42, min_gain=.01)
        self.assertEqual({r["division"] for r in plan["cards"] if "a" in r["readers"]}, set(self.divisions))


class RatingTests(unittest.TestCase):
    def test_perfect_score_and_all_draws_give_finite_ratings_without_uncertainty(self):
        pairs = {("a", "b"): Counter(left=100)}
        ratings, errors, los = fit(["a", "b"], pairs)
        self.assertTrue(1500 < ratings["a"] < 3000)
        self.assertEqual(errors, {})
        self.assertEqual(los, {})
        self.assertEqual(fit(["a", "b"], {("a", "b"): Counter(draw=100)}),
                         ({"a": 1500, "b": 1500}, {}, {}))

    def test_standard_errors_use_within_pair_score_variance(self):
        pairs = {("a", "b"): Counter(left=3, draw=4, right=3)}
        _, errors, los = fit(["b", "a"], pairs)
        self.assertEqual(los, {"a": 0.5})
        expected = (400 / math.log(10)) * math.sqrt(10 * (6 * 0.5**2 / 9)) / 5.25
        for name in ("a", "b"):
            self.assertAlmostEqual(errors[name], expected)
        with np.errstate(invalid="raise", divide="raise"):
            ratings, errors, los = fit(["a", "b"], {("a", "b"): Counter(left=1)})
        self.assertGreater(ratings["a"], ratings["b"])
        self.assertEqual(errors, {})
        self.assertEqual(los, {})

    def test_adjacent_los_uses_uncertainty_of_the_difference(self):
        ratings, errors, los = fit(["a", "b"], {("a", "b"): Counter(left=2, draw=4, right=4)})
        # 2構成の平均は固定なので、差の標準誤差は片方の標準誤差の2倍になる。
        expected = NormalDist().cdf((ratings["b"] - ratings["a"]) / (2 * errors["b"]))
        self.assertEqual(set(los), {"b"})
        self.assertGreater(expected, 0.5)
        self.assertAlmostEqual(los["b"], expected)

    def test_los_is_undefined_for_a_difference_with_zero_variance(self):
        pairs = {("a", "b"): Counter(draw=50), ("a", "c"): Counter(left=50), ("a", "d"): Counter(draw=50),
                 ("b", "c"): Counter(left=50), ("b", "d"): Counter(draw=50), ("c", "d"): Counter(left=28, draw=22)}
        ratings, errors, los = fit(list("abcd"), pairs)
        upper, lower = rating_order(ratings, ratings)[:2]
        self.assertEqual({upper, lower}, {"a", "b"})
        self.assertAlmostEqual(ratings[upper], ratings[lower])
        self.assertGreater(errors[upper], 0)
        self.assertNotIn(upper, los)
        self.assertIn(lower, los)
