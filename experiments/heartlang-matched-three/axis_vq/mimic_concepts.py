"""Frozen, waveform-only beat measurements for the original-input continuous teacher.

Input is the full prepared 100-Hz recording with A0's original R indices.
These are unvalidated operational measurements, not vendor or human labels.
Landmarks use zero-based sample coordinates; wave endpoints are inclusive.
"""
import numpy as np
from scipy.ndimage import uniform_filter1d


LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
INDEPENDENT = np.array([0, 1, 6, 7, 8, 9, 10, 11])
SHARED_AXES = ("rr_interval", "p_axis", "qrs_axis", "t_axis", "p_duration",
               "pr_segment", "qrs_duration", "jt_interval")
LANDMARKS = ("p_onset", "p_end", "qrs_onset", "qrs_end", "t_onset", "t_end")
# Einthoven and Goldberger limb-lead projections onto x (lead I) and y (inferior).
_H = np.sqrt(3.0) / 2
_PROJECTION = np.array([[1, 0], [.5, _H], [-.5, _H], [-.75, -_H / 2],
                        [.75, -_H / 2], [0, _H]])


def _outer_edges(profile, anchor, threshold, quiet):
    """Find both threshold crossings; reject excursions cut off by the window."""
    below = profile <= threshold
    runs = np.convolve(below.astype(int), np.ones(quiet, dtype=int), mode="valid") == quiet
    starts = np.flatnonzero(runs)
    left = starts[starts + quiet <= anchor]
    right = starts[starts > anchor]
    if left.size and right.size:
        return int(left[-1] + quiet - 1), int(right[0])
    return None


def _qrs_bounds(profile, r, start, stop):
    """Threshold the local RMS slope around the supplied (unmodified) A0 anchor."""
    a, b = max(start, r - 4), min(stop, r + 5)
    if b <= a or stop - start < 9:
        return None
    peak = a + int(np.argmax(profile[a:b]))
    segment = profile[start:stop]
    floor = np.percentile(segment, 15)
    height = profile[peak] - floor
    if height <= max(1e-8, 1.5 * floor):
        return None
    bounds = _outer_edges(segment, peak - start, floor + .09 * height, 2)
    if bounds is None:
        return None
    on, off = (start + x for x in bounds)
    if on <= r <= off and 3 <= off - on <= 28:
        return on, off
    return None


def _wave_bounds(clean, good, noise, start, stop, minimum_span, qrs_scale):
    """P/T envelope on readable independent leads after removing a local linear baseline."""
    if stop - start < minimum_span + 5:
        return None
    idx = INDEPENDENT[good[INDEPENDENT]]
    if not len(idx):
        return None
    segment = clean[idx, start:stop]
    left = np.median(segment[:, :3], axis=1)
    right = np.median(segment[:, -3:], axis=1)
    baseline = left[:, None] + (right - left)[:, None] * np.linspace(0., 1., stop-start)
    envelope = np.sqrt(np.mean((segment - baseline) ** 2, axis=0))
    peak = int(np.argmax(envelope))
    height = envelope[peak]
    noise_floor = np.sqrt(np.mean(noise[idx] ** 2))
    if height <= max(1e-8, 4 * noise_floor, .025 * qrs_scale):
        return None
    bounds = _outer_edges(envelope, peak, max(.15 * height, 2 * noise_floor), 2)
    if bounds is None or bounds[1] - bounds[0] < minimum_span:
        return None
    return tuple(start + x for x in bounds)


def _angle(ecg, good, noise, bounds, baseline):
    """Signed mean area per sample, then least-squares frontal projection in degrees."""
    on, off = bounds
    segment = ecg[:6, on:off+1]
    keep = good[:6] & np.isfinite(segment).all(axis=1) & np.isfinite(baseline[:6])
    if np.count_nonzero(keep) < 2:
        return np.nan
    transform = _PROJECTION[keep]
    areas = segment[keep].mean(axis=1) - baseline[:6][keep]
    xy = np.linalg.lstsq(transform, areas, rcond=None)[0]
    # A flat or almost entirely cancelling wave has an indeterminate direction.
    noise_floor = np.sqrt(np.mean(noise[:6][keep] ** 2)) / np.sqrt(off - on + 1)
    if np.linalg.norm(xy) <= max(1e-8, 3 * noise_floor):
        return np.nan
    return float(np.degrees(np.arctan2(xy[1], xy[0])))


def extract(waveform, peaks, fs=100, lead_names=LEADS):
    """Return shared [beats,8], rel [beats,12], landmarks, G, and opportunities.

    Missing targets are NaN, missing landmark indices -1. Structural opportunity
    flags use recording/lead support independent of delineation success. They
    cannot establish independent clinical P/T readability.
    """
    raw = np.asarray(waveform, dtype=np.float64)
    names = [str(name).upper() for name in lead_names]
    canonical = [name.upper() for name in LEADS]
    if fs != 100 or raw.ndim != 2 or raw.shape[0] != 12 or raw.shape[1] < 3:
        raise ValueError("Expected a full 12-channel recording prepared at 100 Hz")
    if len(names) != 12 or set(names) != set(canonical):
        raise ValueError("Supply all 12 named standard leads")
    ecg = raw[[names.index(name) for name in canonical]]
    r = np.asarray(peaks)
    if r.ndim != 1 or not np.isfinite(r).all() or not np.all(np.floor(r) == r):
        raise ValueError("A0 peaks must be a one-dimensional array of integer samples")
    r = r.astype(np.int64)
    if (np.diff(r) <= 0).any() or (r < 0).any() or (r >= ecg.shape[1]).any():
        raise ValueError("A0 peaks must be ordered, unique and inside the source ECG")
    beats, length = len(r), ecg.shape[1]
    shared = np.full((beats, len(SHARED_AXES)), np.nan, np.float32)
    locations = np.full((beats, len(LANDMARKS)), -1, np.int32)
    amplitude = np.full((beats, 12), np.nan, np.float32)
    available = np.zeros(shared.shape, bool)
    rel_available = np.zeros(amplitude.shape, bool)
    finite = np.isfinite(ecg)
    clean = np.where(finite, ecg, 0.)
    # Only fully observed leads can determine the morphology envelope or angle.
    # Partial leads may still have a valid local Rel measurement.
    good = finite.all(axis=1) & (np.ptp(clean, axis=1) > 1e-8)
    usable = np.zeros(12, bool)
    for lead in range(12):
        observed = ecg[lead, finite[lead]]
        usable[lead] = observed.size > 1 and np.ptp(observed) > 1e-8
    smoothed = uniform_filter1d(clean, size=3, axis=1, mode="nearest")
    diff = np.diff(clean, axis=1)
    noise = 1.4826 * np.median(np.abs(diff - np.median(diff, axis=1, keepdims=True)), axis=1) / np.sqrt(2)
    ind = INDEPENDENT[good[INDEPENDENT]]
    profile = np.zeros(length)
    if len(ind):
        slope = np.gradient(smoothed[ind], axis=1)
        profile = np.sqrt(np.maximum(0., uniform_filter1d(np.mean(slope**2, axis=0), 3)))
    limb_support = np.count_nonzero(good[:6]) >= 2
    if beats:
        shared[1:, 0] = 10 * np.diff(r)
        available[1:, 0] = True
    for i, anchor in enumerate(r):
        previous = r[i-1] if i else None
        following = r[i+1] if i+1 < beats else None
        # Cap the QRS window at 160 ms each side, and at adjacent midpoints.
        qleft = max(0, anchor - 16, (previous + anchor)//2 if previous is not None else 0)
        qright = min(length, anchor + 17, (following + anchor)//2+1 if following is not None else length)
        pleft = max(0, anchor - 36, (previous + anchor)//2 if previous is not None else 0)
        tright = min(length, anchor + 61, following - 12 if following is not None else length)
        q_support = anchor - qleft >= 7 and qright - anchor > 7 and bool(len(ind))
        p_support = anchor - pleft >= 20 and bool(len(ind))
        t_support = tright - anchor >= 24 and bool(len(ind))
        available[i, 1:] = (p_support and limb_support, q_support and limb_support,
                             t_support and limb_support, p_support, p_support and q_support,
                             q_support, q_support and t_support)
        rel_available[i] = q_support & usable & (finite[:, qleft:qright].sum(axis=1) >= 2)
        q = _qrs_bounds(profile, anchor, qleft, qright) if q_support else None
        qon, qoff = q if q else (anchor - 9, anchor + 8)
        qscale = float(np.sqrt(np.mean(np.ptp(smoothed[ind, qleft:qright], axis=1)**2))) if len(ind) else 0.
        p = _wave_bounds(smoothed, good, noise, pleft, max(pleft, qon), 3, qscale) if p_support else None
        t = _wave_bounds(smoothed, good, noise, qoff + 2, tright, 5, qscale) if t_support else None
        for bounds, slot, angle_slot in ((p, 0, 1), (q, 2, 2), (t, 4, 3)):
            if bounds is None:
                continue
            on, off = bounds
            locations[i, slot:slot+2] = (on, off)
            if slot == 2:
                # PR reference immediately before the start of ventricular activation.
                baseline = np.median(clean[:, max(0, on-4):on+1], axis=1)
            else:
                # Average the two adjacent isoelectric levels (local linear baseline).
                baseline = (np.median(clean[:, max(0,on-2):on+1], axis=1)
                            + np.median(clean[:, off:min(length,off+3)], axis=1)) / 2
            shared[i, angle_slot] = _angle(ecg, good, noise, bounds, baseline)
        if p:
            shared[i, 4] = 10 * (p[1] - p[0])
        if q:
            shared[i, 6] = 10 * (qoff - qon)
            if p:
                shared[i, 5] = 10 * (qon - p[1])
            if t:
                shared[i, 7] = 10 * (t[1] - qoff)
            segment = ecg[:, qon:qoff+1]
            for lead in np.flatnonzero(usable):
                vals = segment[lead, np.isfinite(segment[lead])]
                if len(vals) >= 2:
                    amplitude[i, lead] = np.ptp(vals)
    usable_rel_leads = [l for l in INDEPENDENT if np.isfinite(amplitude[:, l]).any()]
    g = float(np.nanmedian(amplitude[:, usable_rel_leads], axis=0).mean()) if usable_rel_leads else np.nan
    rel = amplitude/g if np.isfinite(g) and g > 0 else np.full_like(amplitude, np.nan)
    return {"shared": shared, "rel": rel, "landmarks": locations, "g": g,
            "g_lead_count": len(usable_rel_leads), "peaks": r, "shared_opportunity": available,
            "rel_opportunity": rel_available}
