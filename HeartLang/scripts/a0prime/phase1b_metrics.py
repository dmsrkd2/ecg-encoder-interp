"""Record, pair and dataset statistics for the phase 1b detector comparison."""
from collections import Counter

import numpy as np

from a0prime_tokenizer import beat_geometry

VARIANTS = ("A0", "A0prime", "A0prime_v2")
PAIRS = (("A0", "A0prime"), ("A0", "A0prime_v2"), ("A0prime", "A0prime_v2"))
FS, WIDTH, WORDS, LEADS = 100, 96, 256, 12


def match_pairs(left, right, tolerance):
    """Index pairs: maximum monotone 1:1 cardinality, then minimum total absolute lag.

    Input arrays are sorted sample indices in the same units as the inclusive tolerance.
    Equal objectives prefer matching the current pair, then advancing the earlier peak.
    """
    a = np.asarray(left, dtype=np.int64).tolist()
    b = np.asarray(right, dtype=np.int64).tolist()
    if tolerance < 0 or any(x > y for x, y in zip(a, a[1:])) or any(x > y for x, y in zip(b, b[1:])):
        raise ValueError("match_pairs requires sorted peaks and nonnegative tolerance")
    n, m = len(a), len(b)
    # One more match is always worth more than every possible timing improvement.
    bonus = (min(n, m) + 1) * (tolerance + 1)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row, below = scores[i], scores[i + 1]
        ai = a[i]
        for j in range(m - 1, -1, -1):
            distance = abs(ai - b[j])
            matched = bonus - distance + below[j+1] if distance <= tolerance else -1
            row[j] = max(below[j], row[j+1], matched)
    pairs = []
    i = j = 0
    while i < n and j < m:
        distance = abs(a[i] - b[j])
        if distance <= tolerance and scores[i][j] == bonus - distance + scores[i+1][j+1]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif scores[i+1][j] > scores[i][j+1] or (scores[i+1][j] == scores[i][j+1] and a[i] <= b[j]):
            i += 1
        else:
            j += 1
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def median(values):
    return float(np.median(values)) if len(values) else None


def pair_metrics(left, right):
    pairs = match_pairs(left, right, 15)
    deltas = (right[pairs[:, 1]] - left[pairs[:, 0]]) * 10
    unmatched = len(left) + len(right) - 2 * len(pairs)
    total = len(left) + len(right)
    phase = bool(total and abs(len(left) - len(right)) <= 1 and 2 * unmatched > total)
    nearest = None
    if phase and len(left) and len(right):
        nearest_idx = np.argmin(np.abs(right[None, :] - left[:, None]), axis=1)
        nearest = median((right[nearest_idx] - left) * 10)
    return dict(left_count=len(left), right_count=len(right), matches=len(pairs), unmatched=unmatched,
                unmatched_fraction=unmatched / total if total else None, phase=int(phase),
                matched_signed_median_ms=median(deltas), matched_abs_median_ms=median(np.abs(deltas)),
                nearest_signed_median_ms=nearest), deltas


def record_metrics(peaks, total_samples, eval_samples, reference):
    peaks = np.asarray(peaks, dtype=np.int64)
    counted = peaks[peaks < eval_samples]
    n = len(counted)
    bpm = 6000. / np.median(np.diff(counted)) if n >= 2 else None
    expected = reference * (eval_samples / FS) / 60 if reference is not None else None
    error = n - expected if expected is not None else None
    ratio = bpm / reference if bpm is not None and reference is not None else None
    geometry = beat_geometry(peaks, total_samples, WIDTH)
    beat_lengths = geometry[:, 3] - geometry[:, 2]
    evaluated_words = n * LEADS
    available = len(peaks) * LEADS
    kept = min(available, WORDS)
    order = np.arange(kept) % len(peaks) if kept else np.empty(0, np.int64)
    pad_time = int(np.count_nonzero(peaks[order] >= eval_samples))
    missing = max(0, LEADS - ((kept + len(peaks) - 1) // len(peaks))) if kept else LEADS
    inner_pad = int(np.sum(WIDTH - beat_lengths[order]))
    blank_words = WORDS - kept
    return dict(
        count=n, full_count=len(peaks), fewer_than_3=int(n < 3), hr_unavailable=int(n < 2),
        hr_bpm=bpm, hr_abs_error_bpm=abs(bpm - reference) if ratio is not None else None,
        hr_ratio=ratio, double_hr=int(1.7 <= ratio <= 2.3) if ratio is not None else None,
        expected_beats=expected, count_error=error, count_within2=int(abs(error) <= 2) if error is not None else None,
        count_over2=int(error > 2) if error is not None else None, count_under2=int(error < -2) if error is not None else None,
        count_over_eq3=int(error >= 3) if error is not None else None,
        count_under_eq3=int(error <= -3) if error is not None else None,
        rr_jitter_ms=median(np.abs(np.diff(counted, n=2)) * 10), full_words=available, retained_words=kept,
        truncated=int(available > WORDS), words_lost=available-kept, no_words_leads=missing,
        leads_lost_to_cap=missing if available > WORDS else 0,
        padding_time_words=pad_time, padding_time_fraction=pad_time / kept if kept else None,
        padding_time_fraction_sentence=pad_time / WORDS, evaluated_truncated=int(evaluated_words > WORDS),
        evaluated_words_lost=max(0, evaluated_words - WORDS),
        blank_words=blank_words, geometry_padding_samples=inner_pad,
        word_padding_fraction=inner_pad / (WIDTH * kept) if kept else None,
        strict_zero_padding_samples=inner_pad + blank_words * WIDTH,
        geometry_record_padding_fraction=(inner_pad + blank_words * WIDTH) / (WIDTH * WORDS)), counted


def fraction(n, total):
    return {"n": int(n), "denominator": int(total), "rate": n / total if total else None}


def dist(values):
    values = [x for x in values if x is not None]
    if not values:
        return {"n": 0, "mean": None, "p05": None, "median": None, "p95": None}
    q = np.percentile(values, [5, 50, 95])
    return dict(n=len(values), mean=float(np.mean(values)), p05=float(q[0]), median=float(q[1]), p95=float(q[2]))


def summarize(records):
    def column(key):
        return [r[key] for r in records if r[key] is not None]

    out = {}
    for name in ("fewer_than_3", "hr_unavailable", "double_hr", "count_within2", "count_over2", "count_under2",
                 "count_over_eq3", "count_under_eq3", "truncated", "evaluated_truncated"):
        values = column(name)
        out[name] = fraction(sum(values), len(values))
    for name in ("count", "hr_abs_error_bpm", "rr_jitter_ms", "words_lost", "no_words_leads", "leads_lost_to_cap",
                 "padding_time_fraction", "padding_time_fraction_sentence", "evaluated_words_lost", "blank_words", "word_padding_fraction", "geometry_record_padding_fraction"):
        out[name] = dist(column(name))
    for name in ("retained_words", "words_lost", "leads_lost_to_cap", "padding_time_words", "blank_words"):
        out[name + "_total"] = int(sum(column(name)))
    out["padding_time_fraction_pooled"] = fraction(out["padding_time_words_total"], out["retained_words_total"])
    out["padding_time_fraction_sentences_pooled"] = fraction(out["padding_time_words_total"], len(records) * WORDS)
    out["fewer_than_3_eligible"] = fraction(sum(r["fewer_than_3"] for r in records if r["used_leads"] > 0),
                                            sum(r["used_leads"] > 0 for r in records))
    out["count_hist"] = dict(sorted(Counter(column("count")).items()))
    out["no_words_leads_hist"] = dict(sorted(Counter(column("no_words_leads")).items()))
    return out


def gates(variants):
    a0 = variants["A0"]["fewer_than_3_eligible"]["rate"]
    gates_by_variant = {}
    for variant, summary in variants.items():
        below3 = summary["fewer_than_3_eligible"]["rate"]
        mae = summary["hr_abs_error_bpm"]["mean"]
        double = summary["double_hr"]["rate"]
        count_ok = summary["count_within2"]["rate"]
        results = {
            "a_fewer3_le_A0": below3 <= a0 if below3 is not None and a0 is not None else None,
            "b_mae_le_1p6": mae <= 1.6 if mae is not None else None,
            "c_double_hr_le_0p001": double <= 0.001 if double is not None else None,
            "d_count_within2_ge_0p988": count_ok >= 0.988 if count_ok is not None else None,
        }
        gates_by_variant[variant] = {**results, "all_pass": all(value is True for value in results.values())}
    return gates_by_variant
