from itertools import combinations

import numpy as np

from scripts.a0prime.phase1b_metrics import match_pairs, pair_metrics, record_metrics


def test_optimal_ordered_matching_against_small_exhaustive_oracle():
    # This includes competing matches where taking the earliest feasible pair increases lag.
    rng = np.random.RandomState(4)
    for _ in range(50):
        a, b = [np.sort(rng.choice(25, size=5, replace=False)) for _ in range(2)]
        scores = [(0, 0)]
        for n in range(1, 6):
            for aa in combinations(a, n):
                for bb in combinations(b, n):
                    lag = np.abs(np.array(aa) - bb)
                    if max(lag) <= 3:
                        scores.append((n, -sum(lag)))
        pair = match_pairs(a, b, 3)
        assert (len(pair), -sum(abs(a[pair[:, 0]] - b[pair[:, 1]]))) == max(scores)


def test_phase_lag_cutoff_sign_and_record_edges():
    row, offsets = pair_metrics(np.array([100, 200, 300]), np.array([115, 216, 316]))
    assert row["phase"] and row["matches"] == 1 and offsets.tolist() == [150]
    assert row["matched_signed_median_ms"] == 150 and row["nearest_signed_median_ms"] == 160
    empty, _ = record_metrics([], 1000, 500, 35.)
    assert empty["hr_unavailable"] and empty["rr_jitter_ms"] is None
    # Expected 2.9167, which must stay outside the inclusive ±2 band for count 0.
    assert not empty["count_within2"] and empty["count_under2"] and not empty["count_under_eq3"]


def test_cpsc_physical_window_and_original_sentences_remain_distinct():
    peaks = np.arange(20, 990, 35)
    stats, counted = record_metrics(peaks, 1000, 500, 170.)
    assert max(counted) < 500 and stats["full_count"] > stats["count"]
    assert stats["truncated"] and not stats["evaluated_truncated"]
    retained = np.tile(peaks, 12)[:256]
    assert stats["padding_time_words"] == sum(retained >= 500)
    assert stats["no_words_leads"] == 12 - len(set(np.repeat(np.arange(12), len(peaks))[:256]))
    assert stats["rr_jitter_ms"] == 0
