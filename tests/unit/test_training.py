"""Unit tests for threshold selection and ranking metrics. REQ-07, REQ-20."""

import numpy as np

from noshow_risk.training import choose_thresholds, precision_at, recall_at, top_k_mask


def test_d02_threshold_not_rounded_over_a_plateau():
    # 70% low scores, then a 12% plateau at 0.29557 that straddles the 80th percentile, then 18% high
    p = np.concatenate([np.full(700, 0.05), np.full(120, 0.29557), np.full(180, 0.36)])
    high, medium = choose_thresholds(p)
    assert (p >= high).mean() >= 0.20           # the plateau is inside the High band
    assert (p >= round(float(np.quantile(p, 0.8)), 2)).mean() < 0.20  # the old rounding lost it
    assert medium < high


def test_thresholds_on_smooth_scores_give_requested_shares():
    p = np.linspace(0, 1, 10_001)
    high, medium = choose_thresholds(p)
    assert abs((p >= high).mean() - 0.20) < 0.001 and abs((p >= medium).mean() - 0.40) < 0.001


def test_top_k_and_recall_precision():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    score = np.array([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2])
    assert top_k_mask(score, 0.2, 0).sum() == 2
    assert recall_at(y, score, 0.2) == 1 / 3 and precision_at(y, score, 0.2) == 0.5
    tied = np.zeros(10)
    assert top_k_mask(tied, 0.2, 1).tolist() == top_k_mask(tied, 0.2, 1).tolist()  # seeded tie-break
