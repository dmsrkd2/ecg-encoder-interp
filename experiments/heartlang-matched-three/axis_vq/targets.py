"""Lead-local morphology measurements from original HeartLang A0 patches.

All windows below are inclusive. At 100 Hz one sample is 10 ms. The
reference point is the strongest absolute first difference within ±70 ms of
the nominal patch center (sample 48). It is a slope anchor, not an R peak.
Equal slopes prefer the one closest to 48, then the earlier one. An anchor
at the edge of the search is uncertain and has no targets.

* qrs_slope_width_ms: 10th-to-90th percentile span of the squared local
  first differences in ±100 ms about the anchor, in ms. This is an energy
  concentration measure, not a delineated clinical QRS duration.
* qrs_peak_to_peak: max minus min in the same local window, in input units.
* late_deflection: signed largest departure in +120…+380 ms from the local
  reference median at −200…−120 ms, in input units. A three-sample running
  median suppresses isolated late spikes. Equally large opposing extrema
  have ambiguous polarity and are ignored. No T-wave delineation is assumed.

Original A0 does not store a sample-level padding mask. Requiring each
window to lie between the first and last nonzero samples gives conservative
coverage. Genuine edge zeros may therefore remove a target, while internal
zero crossings remain available. Missing targets are zero with validity
False. No scaling, population statistics or external reference is used.
"""

import torch


AXIS_NAMES = ("qrs_slope_width_ms", "qrs_peak_to_peak", "late_deflection")
SAMPLE_MS = 10
PATCH_LENGTH = 96
CENTER = 48
ANCHOR_RADIUS = 7
QRS_RADIUS = 10
REFERENCE = (-20, -12)
LATE = (12, 38)


def _window(signal, anchor, first, last):
    offsets = torch.arange(first, last + 1, device=signal.device)
    return signal.gather(-1, anchor.unsqueeze(-1) + offsets)


@torch.no_grad()
def measure_axes(patches, channels):
    """Return raw float32 measurements and bool validity, both [B,N,3]."""
    if patches.ndim != 3 or patches.shape[-1] != PATCH_LENGTH:
        raise ValueError("Expected A0 patches with shape [batch, words, 96]")
    if channels.shape != patches.shape[:2]:
        raise ValueError("Channel IDs must match the [batch, words] dimensions")
    if channels.device != patches.device:
        raise ValueError("Channel IDs and patches must be on the same device")

    signal = patches.to(torch.float32)
    finite = signal.isfinite().all(dim=-1)
    # Skip the whole lead word when a sample is invalid. Use finite values
    # for intermediate calculations so an ignored word cannot produce NaNs.
    signal = torch.where(signal.isfinite(), signal, 0.0)
    sample = torch.arange(PATCH_LENGTH, device=signal.device)
    nonzero = signal.ne(0)
    first = torch.where(nonzero, sample, PATCH_LENGTH).amin(dim=-1)
    last = torch.where(nonzero, sample, -1).amax(dim=-1)

    # Differences are indexed by the right-hand sample. Include only
    # observed differences to avoid mistaking padding jumps for QRS slopes.
    search = torch.arange(CENTER - ANCHOR_RADIUS, CENTER + ANCHOR_RADIUS + 1,
                          device=signal.device)
    supported = (first.unsqueeze(-1) < search) & (search <= last.unsqueeze(-1))
    delta = (signal[..., search] - signal[..., search - 1]).abs()
    delta = delta.masked_fill(~supported, -1.0)
    maximum = delta.amax(dim=-1, keepdim=True)
    distance = (search - CENTER).abs().expand_as(delta)
    position = distance.masked_fill(delta != maximum, PATCH_LENGTH).argmin(dim=-1)
    anchor = search[position]
    anchor_valid = (finite & channels.ge(1) & channels.le(12)
                    & maximum.squeeze(-1).isfinite() & (maximum.squeeze(-1) > 0)
                    & (position > 0) & (position < search.numel() - 1))

    qrs = _window(signal, anchor, -QRS_RADIUS, QRS_RADIUS)
    qrs_valid = anchor_valid & (first <= anchor - QRS_RADIUS) & (last >= anchor + QRS_RADIUS)
    amplitude = qrs.amax(dim=-1) - qrs.amin(dim=-1)
    slope = qrs.diff(dim=-1)
    # Scaling by the maximum does not change energy percentiles and keeps
    # small/large finite inputs from underflowing/overflowing on squaring.
    peak_slope = slope.abs().amax(dim=-1, keepdim=True)
    slope = slope / torch.where(peak_slope > 0, peak_slope, 1.0)
    cumulative = slope.square().cumsum(dim=-1)
    total = cumulative[..., -1:]
    lower = (cumulative < 0.10 * total).sum(dim=-1)
    upper = (cumulative < 0.90 * total).sum(dim=-1)
    width = ((upper - lower) * SAMPLE_MS).float()

    baseline = _window(signal, anchor, *REFERENCE).median(dim=-1).values
    late = _window(signal, anchor, *LATE)
    # Replicate the two in-window endpoints instead of reading outside it.
    padded_late = torch.cat((late[..., :1], late, late[..., -1:]), dim=-1)
    late = padded_late.unfold(-1, 3, 1).median(dim=-1).values - baseline.unsqueeze(-1)
    positive = late.amax(dim=-1)
    negative = late.amin(dim=-1)
    opposite_tie = (positive > 0) & (negative < 0) & torch.isclose(positive, -negative,
                                                                      rtol=1e-5, atol=0.0)
    deflection = torch.where(positive.abs() >= negative.abs(), positive, negative)
    late_valid = (anchor_valid & (first <= anchor + REFERENCE[0]) & (last >= anchor + LATE[1])
                  & ~opposite_tie)

    values = torch.stack((width, amplitude, deflection), dim=-1)
    valid = torch.stack((qrs_valid & (total.squeeze(-1) > 0), qrs_valid, late_valid),
                        dim=-1) & values.isfinite()
    return torch.where(valid, values, 0.0), valid
