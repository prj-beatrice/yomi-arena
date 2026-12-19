"""対戦カードを選び、各カードに原文を割り当てる。"""
import math
import random
from itertools import combinations

import numpy as np

from .rating import comparison_data, estimate_strengths

DIVISIONS = ("open", "kanji")
DEFAULT_MIN_GAIN = 0.002
DEFAULT_MAX_ROUNDS = 10
DEFAULT_CARD_SIZE = 50
DEFAULT_CARDS_PER_ROUND = 3


def priority_pairs(names, scores, min_gain, limit, card_size, rng):
    """既採点の対戦にカードを加えたとき、情報行列の行列式が最も増えるペアを順に選ぶ。"""
    n = len(names)
    candidates = list(combinations(range(n), 2))
    design, totals, wins, _ = comparison_data(names, scores)
    strength, information = estimate_strengths(design, totals, wins)
    basis = np.eye(n)
    weights = {}
    for i, j in candidates:
        odds = math.exp(-abs(strength[i] - strength[j]))
        weights[i, j] = odds / (1 + odds) ** 2

    selected = []
    rng.shuffle(candidates)  # gain の差が丸め誤差の範囲なら、この順序で選ぶ。
    for _ in range(limit):
        # 1 カード分の情報量を反映するたびに、選択済みのペアも含めて再評価する。
        covariance = np.linalg.inv(information)

        best_pair = None
        best_gain = min_gain
        for i, j in candidates:
            variance = covariance[i, i] + covariance[j, j] - 2 * covariance[i, j]
            gain = weights[i, j] * variance
            if gain > best_gain and not math.isclose(gain, best_gain, rel_tol=1e-12, abs_tol=1e-15):
                best_gain, best_pair = gain, (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        selected.append((names[i], names[j]))
        v = basis[i] - basis[j]
        information += card_size * weights[i, j] * np.outer(v, v)
    return selected


def make_plan(names, scores=None, *, seed, card_size=DEFAULT_CARD_SIZE, cards_per_round=DEFAULT_CARDS_PER_ROUND,
              min_gain=DEFAULT_MIN_GAIN, number=1):
    cards = []
    for division in DIVISIONS:
        if scores is None:
            pairs = list(combinations(names, 2))
        else:
            rng = random.Random(f"{seed}:{division}:cards")
            pairs = priority_pairs(names, scores[division], min_gain, cards_per_round, card_size, rng)
        for k, (a, b) in enumerate(pairs, 1):
            cards.append(dict(card_id=f"{number:03d}-{division}-{k:03d}", division=division, readers=[a, b]))
    return dict(method="round_robin" if scores is None else "greedy_d_optimal",
                round=number, seed=seed, card_size=card_size, cards_per_round=cards_per_round, cards=cards)


def assign_samples(plan, samples, offset=0):
    """部門ごとに原文を無作為に割り当て、同じ文書が複数のカードに入らないようにする。"""
    assigned = []
    size = plan["card_size"]
    for division in DIVISIONS:
        cards = [c for c in plan["cards"] if c["division"] == division]
        pool = [r for r in samples if r["division"] == division]
        if len(pool) != size * len(cards):
            raise ValueError(f"{division} needs exactly {size * len(cards)} samples")
        random.Random(f"{plan['seed']}:{division}:allocation").shuffle(pool)
        for i, card in enumerate(cards):
            for row in pool[i * size:(i + 1) * size]:
                assigned.append(dict(row, id=offset + len(assigned) + 1, **card))
    return assigned
