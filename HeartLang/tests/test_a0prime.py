import gzip
import json

import numpy as np
import pytest

import a0prime_tokenizer as prime
from QRSTokenizer import QRSTokenizer


def tokenizer(variant="A0prime", *, leads=None, path="", config=None):
    return QRSTokenizer(100, 256, 96, path, "test", list(range(12)) if leads is None else leads,
                        tokenizer_variant=variant, config=config)


def synthetic_ecg():
    """Analytic P/Q/R/S/T complexes, mixed polarity and unequal amplitudes in mV."""
    peaks = np.r_[65, 65 + np.cumsum([81, 74, 87, 79, 92, 76, 84, 80, 73, 88, 77, 83, 75])]
    t = np.arange(peaks[-1] + 65)
    beat = np.zeros(t.size)
    for r in peaks:
        for center, width, amplitude in [(-18, 2.3, .07), (-3, .9, -.10), (0, 1.4, 1.0),
                                          (3, 1.2, -.18), (22, 4.2, .12)]:
            beat += amplitude * np.exp(-.5 * ((t - r - center) / width) ** 2)
    gains = np.linspace(.3, 1.5, 12)
    gains[2::3] *= -1
    return gains[:, None] * beat, peaks


def f1(reference, detected):
    # Synthetic beats are more than twice the inclusive tolerance apart.
    hits = [np.count_nonzero(np.abs(detected - qrs) <= 15) > 0 for qrs in reference]
    return 2 * sum(hits) / (len(reference) + len(detected))


def test_multilead_detection_with_weak_lead_i():
    signal, truth = synthetic_ecg()
    for weak in (False, True):
        if weak:
            # Near-zero lead I with a residual low-amplitude oscillation.
            signal[0] = 1e-11 * signal[0] + 1e-9 * np.sin(np.arange(signal.shape[1]) * .162)
        result = tokenizer().tokenize_record(signal)
        assert f1(truth, result["qrs_indices"]) >= .99
        assert result["used_lead_count"] == 12 - weak
        if weak:
            assert f1(truth, tokenizer("A0").qrs_detection(signal)) < .90


def test_baseline_centering_on_independent_known_pr_samples(upstream_tokenizer):
    signal, truth = synthetic_ecg()
    t = np.arange(signal.shape[1]) / 100
    signal += .24 + .09 * np.sin(2 * np.pi * .3 * t) + .16 * (t >= t[-1] / 2)
    corrected = tokenizer().tokenize_record(signal)
    plain = tokenizer(config={"baseline_mode": "none"}).tokenize_record(signal)
    qrs = corrected["qrs_indices"]
    assert f1(truth, qrs) >= .99
    np.testing.assert_array_equal(plain["qrs_indices"], qrs)
    assert np.all(plain["baseline_offsets"] == 0)
    # Place independent ground-truth PR samples (120..70 ms before each known
    # R) inside the emitted words using the frozen A0 source-index map.
    oracle = upstream_tokenizer(100, 256, 96, "", "test", [0])
    mapped = oracle.extract_qrs_segments(np.arange(1, len(t) + 1)[None, :], qrs)[0]
    before, after = [], []
    for ch in range(12):
        for j, r in enumerate(truth):
            row = ch * len(qrs) + j
            samples = (mapped[j] >= r - 12 + 1) & (mapped[j] <= r - 7 + 1)
            assert samples.sum() == 6
            before.append(abs(np.median(plain["data"][row, samples])))
            after.append(abs(np.median(corrected["data"][row, samples])))
            # The same lead/beat offset applies to all 96 values including
            # neighboring context; numerical differences are float32 rounding.
            np.testing.assert_allclose(
                corrected["data"][row], plain["data"][row] - corrected["baseline_offsets"][ch, j],
                atol=3e-7, rtol=0)
    assert np.median(before) > .10
    assert np.median(after) < .02


@pytest.mark.parametrize("n,peaks", [
    (360, [2, 27, 57, 194, 350]),  # asymmetry, truncation, both record edges
    (100, [2]),                    # upstream's first+only interval
    (502, [8, 255, 501]),           # long interval adjacent to the right edge
    (1100, list(range(20, 1090, 37))),  # more than 256 words
])
def test_context_mask_and_sequence_against_frozen_a0(n, peaks, monkeypatch, upstream_tokenizer):
    qrs = np.asarray(peaks)
    monkeypatch.setattr(prime, "spatial_detection",
                        lambda ecg, *args: (qrs, np.ones(n), len(ecg)))
    source = np.arange(n, dtype=float)
    signal = np.stack([(ch + 1) * source - 11 * ch for ch in range(12)])
    selected = [7, 0, 11, 1, 8, 2, 4, 5, 6, 3, 9, 10]
    out = tokenizer(leads=selected, config={"baseline_mode": "none"}).tokenize_record(signal)
    oracle = upstream_tokenizer(100, 256, 96, "", "test", selected)

    def upstream_words(data):
        return oracle.qrs_to_sequence(oracle.extract_qrs_segments(data, qrs), qrs)

    owned, channels, times = upstream_words(np.ones_like(signal))
    mapped, _, _ = upstream_words(np.broadcast_to(source + 1, signal.shape))
    np.testing.assert_array_equal(out["own_mask"], owned.astype(bool))
    np.testing.assert_array_equal(out["in_chans"], channels)
    np.testing.assert_array_equal(out["in_times"], times)
    for i, ch in enumerate(channels):
        if ch == 0:
            assert not out["data"][i].any()
            continue
        first = np.flatnonzero(owned[i])[0]
        start = int(mapped[i, first]) - 1 - first
        expected = signal[ch - 1, np.clip(start + np.arange(96), 0, n - 1)]
        np.testing.assert_array_equal(out["data"][i], expected)


def test_short_pr_uses_quietest_40_ms_in_own_beat(monkeypatch):
    qrs = np.array([2, 44])
    energy = np.zeros(82)
    energy[qrs] = 1
    monkeypatch.setattr(prime, "spatial_detection", lambda *args: (qrs, energy, 2))
    signal = np.tile(np.arange(82, dtype=float), (2, 1))
    signal[0, 7:11] = 2.25
    signal[1, 15:19] = -5.25
    out = tokenizer(leads=[0, 1]).tokenize_record(signal)
    np.testing.assert_array_equal(out["baseline_windows"][:, 0], [[7, 11], [15, 19]])
    np.testing.assert_array_equal(out["baseline_offsets"][:, 0], [2.25, -5.25])
    # The second onset is sample 43. The inclusive PR window is [37,42].
    np.testing.assert_array_equal(out["baseline_windows"][:, 1], [[37, 43], [37, 43]])


def test_quality_and_source_fractions_are_applied_in_selected_order():
    signal, truth = synthetic_ecg()
    signal[0] = 1
    signal[1] = np.clip(signal[1], -.001, .001)
    signal[2, :300] = np.nan
    invalid = np.zeros(12)
    invalid[3] = .30
    saturation = np.zeros(12)
    # Lead 1 is clipped in the raw signal. Lead 4 appeared clean after filtering.
    saturation[1] = prime.rail_fractions(signal[1:2])[0]
    saturation[4] = .15
    selected = [6, 3, 11, 0, 2, 4, 1, 8]  # 6, 11, 8 remain
    result = tokenizer(leads=selected).tokenize_record(signal, invalid, saturation)
    assert result["used_lead_count"] == 3
    assert f1(truth, result["qrs_indices"]) >= .99
    np.testing.assert_array_equal(np.unique(result["in_chans"]), [0, 1, 2, 3, 4, 5, 7, 9, 12])


def test_raw_quality_avoids_classifying_artificial_padding_as_clipping():
    source, _ = synthetic_ecg()
    # A prepared signal has a half-record constant tail far from its median.
    prepared = np.concatenate([source, np.full_like(source, -2.)], axis=1)
    assert tokenizer().tokenize_record(prepared)["used_lead_count"] == 0
    result = tokenizer().tokenize_record(prepared, saturation_fractions=prime.rail_fractions(source))
    assert result["used_lead_count"] == 12


def test_no_valid_leads_yields_empty_sentence():
    result = tokenizer().tokenize_record(np.zeros((12, 1000)))
    assert result["used_lead_count"] == 0
    assert not result["qrs_indices"].size
    assert result["baseline_offsets"].shape == (12, 0)
    for key in ("data", "in_chans", "in_times", "own_mask"):
        assert not result[key].any()


def test_batch_cache_bytes_and_prime_isolation(tmp_path, upstream_tokenizer):
    source, _ = synthetic_ecg()
    batch = np.stack([source * gain for gain in [.8, 1., 1.2, 1.5, 2.0]])
    original = tmp_path / "original"
    original.mkdir()
    upstream_tokenizer(100, 256, 96, str(original), "test", list(range(12)))(batch, plot=False)
    cache = tmp_path / "new"
    tokenizer("A0", path=cache)(batch, plot=False)
    saved = {p.name: p.read_bytes() for p in original.glob("*.npy")}
    assert len(saved) == 3
    for filename, blob in saved.items():
        assert (cache / filename).read_bytes() == blob
    # With the exact same requested path, A0prime gets an independent cache.
    model = tokenizer(path=cache)
    model(batch, plot=False)
    actual_dir = cache / "A0prime"
    for filename, blob in saved.items():
        assert (cache / filename).read_bytes() == blob
    masks = np.load(actual_dir / "test_own_mask.npy")
    with gzip.open(actual_dir / "test_metadata.jsonl.gz", "rt") as reader:
        rows = [json.loads(line) for line in reader]
    assert len(rows) == len(batch)
    for i, row in enumerate(rows):
        result = model.tokenize_record(batch[i])
        assert row["input_index"] == i
        assert row["used_lead_count"] == result["used_lead_count"]
        np.testing.assert_array_equal(row["qrs_indices"], result["qrs_indices"])
        np.testing.assert_array_equal(row["baseline_offsets"], result["baseline_offsets"])
        np.testing.assert_array_equal(masks[i], result["own_mask"])
    with pytest.raises(FileExistsError):
        model(batch, plot=False)
    with pytest.raises(FileExistsError):
        tokenizer("A0", path=cache)(batch, plot=False)
