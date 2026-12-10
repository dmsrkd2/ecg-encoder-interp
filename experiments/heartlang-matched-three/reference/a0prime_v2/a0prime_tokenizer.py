"""A0prime preprocessing on the same prepared waveforms used by HeartLang A0."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal
from wfdb import processing
from wfdb.processing.basic import get_filter_gain


@dataclass(frozen=True)
class A0PrimeConfig:
    baseline_mode: str = "beat_median_pr"
    max_invalid_fraction: float = 0.20
    eps: float = 1e-6
    saturation_fraction: float = 0.10
    normalization_percentile: float = 95.0
    onset_lookback_ms: float = 120.0
    onset_peak_fraction: float = 0.10
    pr_start_ms: float = 60.0
    pr_end_ms: float = 10.0
    min_pr_samples: int = 3
    fallback_ms: float = 40.0

    def __post_init__(self):
        if self.baseline_mode not in ("none", "beat_median_pr"):
            raise ValueError("baseline_mode must be none or beat_median_pr")
        if not 0 <= self.max_invalid_fraction <= 1 or not self.eps > 0:
            raise ValueError("invalid lead-quality limits")
        if not 0 < self.saturation_fraction <= 1 or not 0 < self.normalization_percentile <= 100:
            raise ValueError("invalid saturation fraction or normalization percentile")
        if not 0 < self.onset_peak_fraction <= 1 or not self.onset_lookback_ms >= 0:
            raise ValueError("invalid QRS onset parameters")
        if not self.pr_start_ms >= self.pr_end_ms >= 0:
            raise ValueError("PR offsets must satisfy start >= end >= 0")
        if not isinstance(self.min_pr_samples, int) or self.min_pr_samples < 1 or not self.fallback_ms > 0:
            raise ValueError("invalid baseline window length")


@dataclass(frozen=True)
class A0PrimeV2Config(A0PrimeConfig):
    # 2.4 s is the maximum recent RR in WFDB's default 25 bpm configuration.
    recovery_gap_s: float = 2.4
    recovery_cap_percentile: float = 99.0

    def __post_init__(self):
        super().__post_init__()
        if not self.recovery_gap_s > 0 or not 0 < self.recovery_cap_percentile <= 100:
            raise ValueError("invalid v2 dropout recovery settings")


def load_prime_config(variant, config):
    values = dict(vars(config)) if isinstance(config, A0PrimeConfig) else dict(config or {})
    overrides = values.pop("v2", {})
    if variant == "A0prime_v2":
        return A0PrimeV2Config(**{**values, **overrides})
    return A0PrimeConfig(**values)


@lru_cache(maxsize=8)
def _xqrs_filter(fs):
    # Coefficients and passband gain from WFDB 4.1.2 XQRS._bandpass.
    low, high = 5.0, 20.0
    b, a = signal.butter(2, [2 * low / fs, 2 * high / fs], "pass")
    gain = 2 * get_filter_gain(b, a, (low + high) / 2, fs)
    return b, a, gain


class _SpatialXQRS(processing.XQRS):
    """Inject the already bandpass-filtered lead energy at WFDB's MWI input."""
    def _bandpass(self, fc_low=5, fc_high=20):
        self.fc_low, self.fc_high = fc_low, fc_high
        self.filter_gain = _xqrs_filter(self.fs)[2]
        self.sig_f = self.sig[self.sampfrom:self.sampto]


def rail_fractions(ecg, eps=1e-6):
    """Fraction of finite samples at empirical rails distinct from the median."""
    ecg = np.asarray(ecg)
    if len(ecg) == 0:
        return np.empty(0)
    if not np.isfinite(ecg).all():
        fractions = np.zeros(len(ecg))
        for i, row in enumerate(ecg):
            finite = row[np.isfinite(row)]
            if len(finite):
                fractions[i] = rail_fractions(finite[None, :], eps)[0]
        return fractions
    lo = np.min(ecg, axis=1, keepdims=True)
    hi = np.max(ecg, axis=1, keepdims=True)
    mid = np.median(ecg, axis=1, keepdims=True)
    # A flat isoelectric line at the median is not itself evidence of clipping.
    rails = ((ecg == lo) & (mid - lo > eps)) | ((ecg == hi) & (hi - mid > eps))
    return np.mean(rails, axis=1)


def _fractions(values, channels):
    values = np.asarray(values)
    if values.shape != (channels,) or not np.all((values >= 0) & (values <= 1)):
        raise ValueError("lead quality requires one fraction [0, 1] per lead")
    return values


def spatial_energy(ecg, fs, cfg, invalid_fractions=None, saturation_fractions=None):
    """Return normalized multilead energy on the input grid and contributing lead count."""
    channels, n_samples = ecg.shape
    if invalid_fractions is None:
        invalid_fractions = np.mean(~np.isfinite(ecg), axis=1)
    ratios = _fractions(invalid_fractions, channels)

    # A nonfinite sample left by the upstream pipeline makes filtfilt nonfinite
    # throughout a lead. Do not impute or alter the waveform at tokenizer time.
    eligible = (ratios <= cfg.max_invalid_fraction) & np.isfinite(ecg).all(axis=1)
    if saturation_fractions is not None:
        eligible &= _fractions(saturation_fractions, channels) < cfg.saturation_fraction
    candidates = ecg[eligible]
    if len(candidates):
        candidates = candidates[np.std(candidates, axis=1) >= cfg.eps]
    # Raw rails are authoritative when known. The upstream crop/pad and
    # resampling steps can either create artificial plateaus or erase them.
    if len(candidates) and saturation_fractions is None:
        candidates = candidates[rail_fractions(candidates, cfg.eps) < cfg.saturation_fraction]

    energy = np.zeros(n_samples, dtype=np.float64)
    used_count = 0
    if len(candidates):
        b, a, _ = _xqrs_filter(fs)
        filtered = signal.filtfilt(b, a, candidates, axis=1)
        scales = np.percentile(np.abs(filtered), cfg.normalization_percentile, axis=1)
        # A non-flat, sparse lead can have zero 95th percentile.
        normalized = filtered / np.maximum(scales[:, None], cfg.eps)
        energy = np.sum(normalized ** 2, axis=0)
        used_count = len(normalized)
    return energy, used_count


def _xqrs_peaks(detector_input, fs):
    detector = _SpatialXQRS(detector_input, fs)
    detector.detect(verbose=False)
    return np.asarray(detector.qrs_inds, dtype=np.int64)


def v2_detection_from_energy(energy, fs, cfg, original_indices=None):
    """Recover long detection gaps using bounded spatial magnitude, retaining MWI timing."""
    original = (_xqrs_peaks(energy, fs) if original_indices is None
                else np.asarray(original_indices, dtype=np.int64))
    edges = np.r_[0, original, len(energy)]
    long_gaps = np.flatnonzero(np.diff(edges) > cfg.recovery_gap_s * fs)
    if not len(long_gaps) or not np.any(energy):
        return original
    magnitude = np.sqrt(energy)
    retry = _xqrs_peaks(np.minimum(magnitude, np.percentile(magnitude, cfg.recovery_cap_percentile)), fs)
    if len(original) < 3:
        return retry if len(retry) >= 3 else original

    # Preserve the primary detections in the rest of the record. Only use
    # retry MWI maxima in a dropout, outside every existing QRS refractory period.
    refractory = int(processing.XQRS.Conf().ref_period * fs)
    recovered = []
    for gap in long_gaps:
        left = edges[gap] + refractory if gap else -1
        right = edges[gap + 1] - refractory if gap < len(original) else len(energy)
        recovered.extend(retry[(retry > left) & (retry < right)])
    return np.sort(np.r_[original, np.asarray(recovered, dtype=np.int64)])


def spatial_detection(ecg, fs, cfg, invalid_fractions=None, saturation_fractions=None):
    """Return accepted MWI indices, spatial energy, and number of contributing leads."""
    energy, used_count = spatial_energy(ecg, fs, cfg, invalid_fractions, saturation_fractions)
    if not used_count:
        return np.empty(0, dtype=np.int64), energy, 0
    if isinstance(cfg, A0PrimeV2Config):
        peaks = v2_detection_from_energy(energy, fs, cfg)
    else:
        peaks = _xqrs_peaks(energy, fs)
    return peaks, energy, used_count


def beat_geometry(qrs_indices, n_samples, token_len=96):
    """Rows are beat bounds, emitted source bounds (both half-open), and word offset."""
    qrs = np.asarray(qrs_indices, dtype=np.int64)
    if not qrs.size:
        return np.empty((0, 5), dtype=np.int64)
    half = token_len // 2
    mids = (qrs[:-1] + qrs[1:]) // 2
    own_start = np.r_[max(qrs[0] - half, 0), mids]
    last_end = own_start[0] + token_len if qrs.size == 1 else qrs[-1] + half
    own_end = np.r_[mids, min(last_end, n_samples)]
    long = own_end - own_start > token_len
    src_start = np.where(long, np.maximum(qrs - half, 0), own_start)
    src_end = np.where(long, np.minimum(src_start + token_len, n_samples), own_end)
    offset = np.maximum(half - (qrs - src_start), 0)
    src_end = np.minimum(src_end, src_start + token_len - offset)
    return np.column_stack([own_start, own_end, src_start, src_end, offset])


def _medians(values):
    if np.all(np.isfinite(values)):
        return np.median(values, axis=1)
    result = np.full(len(values), np.nan)
    for i, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if finite.size:
            result[i] = np.median(finite)
    return result


def _quiet_windows(ecg, start, end, width):
    """First minimum-variance finite window per lead, within the entire beat."""
    width = min(width, end - start)
    windows = np.lib.stride_tricks.sliding_window_view(ecg[:, start:end], width, axis=1)
    with np.errstate(invalid="ignore"):
        variance = np.var(windows, axis=-1)
    costs = np.where(np.isfinite(variance), variance, np.inf)
    best = np.argmin(costs, axis=1)
    # If all windows contain nonfinite samples, prefer the one with the
    # most actual signal. _medians ignores missing values in this window.
    missing = ~np.any(np.isfinite(costs), axis=1)
    if np.any(missing):
        best[missing] = np.argmax(np.isfinite(windows[missing]).sum(axis=-1), axis=1)
    return start + best, width


def beat_baselines(ecg, peaks, energy, geometry, fs, cfg):
    """Applied offsets, windows, and post-correction medians for every lead × beat."""
    channels = len(ecg)
    intervals = np.empty((channels, len(peaks), 2), dtype=np.int32)
    offsets = np.zeros((channels, len(peaks)), dtype=np.float64)
    residuals = np.empty_like(offsets)
    lookback, far, near, quiet = [int(round(ms * fs / 1000)) for ms in (
        cfg.onset_lookback_ms, cfg.pr_start_ms, cfg.pr_end_ms, cfg.fallback_ms
    )]
    for j, qrs in enumerate(peaks):
        own_start, own_end = geometry[j, :2]
        left = max(own_start if j else 0, qrs - lookback)
        threshold = cfg.onset_peak_fraction * np.max(energy[own_start:own_end])
        crossings = np.flatnonzero(energy[left:qrs + 1] < threshold)
        onset = left + crossings[-1] if crossings.size else left
        start = max(own_start if j else 0, onset - far)
        end = min(own_end, onset - near + 1)  # PR endpoints are inclusive.
        if end - start >= cfg.min_pr_samples:
            intervals[:, j, :] = (start, end)
            samples = ecg[:, start:end]
        else:
            starts, width = _quiet_windows(ecg, own_start, own_end, max(1, quiet))
            intervals[:, j, 0] = starts
            intervals[:, j, 1] = starts + width
            samples = ecg[np.arange(channels)[:, None], starts[:, None] + np.arange(width)]
        centers = _medians(samples)
        if cfg.baseline_mode == "beat_median_pr":
            offsets[:, j] = np.where(np.isfinite(centers), centers, 0.0)
        residuals[:, j] = _medians(samples - offsets[:, j, None])
    return offsets, intervals, residuals


def prime_record(ecg, used_channels, fs, max_len, token_len, cfg,
                 invalid_fractions=None, saturation_fractions=None):
    peaks, energy, used_count = spatial_detection(ecg, fs, cfg, invalid_fractions, saturation_fractions)
    geometry = beat_geometry(peaks, ecg.shape[1], token_len)
    offsets, windows, residuals = beat_baselines(ecg, peaks, energy, geometry, fs, cfg)
    data = np.zeros((max_len, token_len), dtype=np.float32)
    mask = np.zeros((max_len, token_len), dtype=bool)
    chans = np.zeros(max_len, dtype=np.int32)
    times = np.zeros(max_len, dtype=np.int32)
    n_words = min(max_len, len(peaks) * len(used_channels))
    if n_words:
        channel, beat = np.divmod(np.arange(n_words), len(peaks))
        src_start, src_end, offset = geometry[beat, 2:].T
        index = src_start[:, None] - offset[:, None] + np.arange(token_len)
        mask[:n_words] = (index >= src_start[:, None]) & (index < src_end[:, None])
        # Clip before indexing: at record boundaries the first/last value repeats.
        index = np.clip(index, 0, ecg.shape[1] - 1)
        data[:n_words] = ecg[channel[:, None], index] - offsets[channel, beat, None]
        chans[:n_words] = np.asarray(used_channels)[channel] + 1
        times[:n_words] = peaks[beat] // 100 + 1
    return dict(data=data, in_chans=chans, in_times=times, own_mask=mask,
                used_lead_count=used_count, qrs_indices=peaks, baseline_offsets=offsets,
                baseline_windows=windows, baseline_residuals=residuals)
