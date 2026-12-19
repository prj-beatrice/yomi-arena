import math
from collections import Counter
from itertools import pairwise
from statistics import NormalDist

import numpy as np


PRIOR_PRECISION = 1 / 2**2


def rating_order(names, ratings):
    return sorted(names, key=lambda name: (-ratings.get(name, 0), name))


def comparison_data(names, pairs):
    """有効な対戦のあるペアごとに、対比行、件数、得点の和と二乗和を作る。"""
    index = {name: i for i, name in enumerate(names)}
    design, totals, wins, squared_scores = [], [], [], []
    for (a, b), counts in pairs.items():
        total = counts["left"] + counts["right"] + counts["draw"]
        if total:
            v = np.zeros(len(names))
            v[index[a]], v[index[b]] = 1, -1
            design.append(v)
            totals.append(total)
            wins.append(counts["left"] + counts["draw"] / 2)
            squared_scores.append(counts["left"] + counts["draw"] / 4)
    x = np.array(design).reshape(len(design), len(names))
    return x, np.array(totals), np.array(wins), np.array(squared_scores)


def estimate_strengths(x, n, y):
    """対数強度の事前分布を N(0, 2²) として、強度と情報行列を推定する。"""
    strength = np.zeros(x.shape[1])
    prior = PRIOR_PRECISION * np.eye(x.shape[1])

    def information(p):
        return (x.T * (n * p * (1 - p))) @ x + prior

    p = np.full(len(n), 0.5)
    for _ in range(100):
        grad = x.T @ (y - n * p) - PRIOR_PRECISION * strength
        step = np.linalg.solve(information(p), grad)
        strength += step
        p = 1 / (1 + np.exp(-(x @ strength)))
        if max(abs(step)) < 1e-9:
            return strength, information(p)
    raise ValueError("レーティング計算が収束しませんでした")


def fit(names, pairs):
    x, n, y, squared_scores = comparison_data(names, pairs)
    if not len(n) or np.linalg.matrix_rank(x) != len(names) - 1:
        return {}, {}, {}
    strength, info = estimate_strengths(x, n, y)
    ratings = dict(zip(names, (1500 + (strength - strength.mean()) * 400 / math.log(10)).tolist()))
    if min(n) < 2:
        return ratings, {}, {}
    # 各ペアの合計得点の分散は、1件あたりの得点の不偏分散に件数を掛けて推定する。
    score_variances = (n * squared_scores - y**2) / (n - 1)
    # 平均レーティングを1500に固定し、合計得点の分散から各レーティングの標準誤差を求める。
    influence = np.linalg.solve(info, x.T)
    influence -= influence.mean(axis=0)
    se = np.sqrt((influence**2) @ score_variances)
    # 理論上ゼロの標準誤差に残る丸め誤差は、他の標準誤差と同じ尺度で除く。
    roundoff = se.max() * 1e-12
    standard_errors = {name: error * 400 / math.log(10) for name, error in zip(names, se.tolist()) if error > roundoff}
    los = {}
    index = {name: i for i, name in enumerate(names)}
    for upper, lower in pairwise(rating_order(names, ratings)):
        i, j = index[upper], index[lower]
        # 影響度の差から直接分散を求めると、両者の推定値の共分散も反映される。
        difference_se = math.sqrt((influence[i] - influence[j])**2 @ score_variances)
        if difference_se > roundoff:
            los[upper] = NormalDist().cdf((strength[i] - strength[j]) / difference_se)
    return ratings, standard_errors, los


def tally(records, scores):
    """対戦成績に今回の判定を加える。未判定は採点件数に含めない。"""
    for row in records:
        a, b = row["readers"]
        counts = scores.setdefault(row["division"], {}).setdefault((a, b), Counter())
        if row["reason"] == "unjudged":
            counts["unjudged"] += 1
        elif row["winner"] is None:
            counts["draw"] += 1
            if row["reason"] == "identical":
                counts["identical"] += 1
        else:
            counts["left" if row["winner"] == a else "right"] += 1
