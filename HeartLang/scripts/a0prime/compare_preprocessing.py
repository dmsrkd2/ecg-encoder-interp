"""Compare record-level HeartLang preprocessing and export statistics without training."""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from QRSTokenizer import QRSTokenizer
from a0prime_tokenizer import beat_geometry
from scripts.a0prime.datasets_io import iter_records, load_record, read_paths

DATASETS = ("CPSC2018", "CSN", "PTB-XL", "MIMIC-IV-ECG")
FS, WIDTH, WORDS = 100, 96, 256
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
FIELDS = (
    "dataset record_id split a0_count prime_count count_delta unmatched_150ms used_leads "
    "reference_bpm a0_bpm prime_bpm a0_abs_error_bpm prime_abs_error_bpm "
    "a0_populated_words a0_empty_words a0_padding_in_words a0_record_padding a0_padded_samples_hist "
    "prime_baseline_before_abs_p50 prime_baseline_before_abs_p95 prime_baseline_after_abs_p50 "
    "prime_baseline_after_abs_p95 lead_i_qrs_mv lead_i_low a0_indices prime_indices"
).split()
TOKENIZERS = None


def setup_tokenizers(config):
    global TOKENIZERS
    TOKENIZERS = [
        QRSTokenizer(FS, WORDS, WIDTH, "", "", list(range(len(LEADS))), tokenizer_variant=variant, config=config)
        for variant in ("A0", "A0prime")
    ]


def matched_count(left, right, tolerance=15):
    """Maximum number of one-to-one ordered matches within an inclusive window."""
    i = j = matches = 0
    while i < len(left) and j < len(right):
        if left[i] < right[j] - tolerance:
            i += 1
        elif right[j] < left[i] - tolerance:
            j += 1
        else:
            matches += 1
            i += 1
            j += 1
    return matches


def quantiles(values, percentiles):
    if len(values):
        return np.percentile(values, percentiles).tolist()
    return [None] * len(percentiles)


def heart_rate(peaks):
    return 60.0 * FS / np.median(np.diff(peaks)) if len(peaks) > 1 else None


def padding_histogram(peaks, n_samples):
    geometry = beat_geometry(peaks, n_samples, WIDTH)
    lengths = geometry[:, 3] - geometry[:, 2]
    retained = np.tile(WIDTH - lengths, len(LEADS))[:WORDS]
    return np.bincount(retained.astype(int), minlength=WIDTH + 1)


def lead_i_amplitude(signal_mv, peaks):
    if signal_mv is None:
        return None
    lead = signal_mv[0]
    amplitudes = []
    for peak in peaks:
        window = lead[max(0, peak - 6):peak + 7]
        finite = window[np.isfinite(window)]
        if finite.size >= 2:
            amplitudes.append(np.ptp(finite))
    return float(np.median(amplitudes)) if amplitudes else None


def compare_record(spec):
    try:
        signal = load_record(spec)
        a0, prime = TOKENIZERS
        left = np.asarray(a0.qrs_detection(signal.data), dtype=int)
        result = prime.tokenize_record(signal.data, invalid_fractions=signal.nan_fraction,
                                       saturation_fractions=signal.saturation_fraction)
        right = np.asarray(result["qrs_indices"], dtype=int)
        hist = padding_histogram(left, signal.data.shape[1])
        populated = int(hist.sum())
        inner = int(np.arange(WIDTH + 1) @ hist)
        empty = WORDS - populated
        residuals = result["baseline_residuals"]
        measured = np.isfinite(residuals) & np.isfinite(result["baseline_offsets"])
        before = np.abs((result["baseline_offsets"] + residuals)[measured])
        after = np.abs(residuals[measured])
        baseline = quantiles(before, [50, 95]) + quantiles(after, [50, 95])
        mv = lead_i_amplitude(signal.physical_mv, right if len(right) else left)
        reference = spec.reference_bpm
        if reference is not None and (not np.isfinite(reference) or reference <= 0):
            reference = None
        hr_left, hr_right = heart_rate(left), heart_rate(right)

        def error(bpm):
            return abs(bpm - reference) if bpm is not None and reference is not None else None

        row = dict(zip(FIELDS, (
            spec.dataset, spec.record_id, spec.split, len(left), len(right), len(right) - len(left),
            len(left) + len(right) - 2 * matched_count(left, right), result["used_lead_count"],
            reference, hr_left, hr_right, error(hr_left), error(hr_right), populated, empty,
            inner / (populated * WIDTH) if populated else None, (inner + empty * WIDTH) / (WORDS * WIDTH),
            json.dumps({str(i): int(hist[i]) for i in np.flatnonzero(hist)}, separators=(",", ":")),
            *baseline, mv, (int(mv < 0.3) if mv is not None else None),
            json.dumps(left.tolist(), separators=(",", ":")), json.dumps(right.tolist(), separators=(",", ":")),
        )))
        return row, hist, before, after
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def number(value):
    return "NA" if value is None else f"{value:.4g}"


def mean(values):
    return np.mean(values) if values else None


def mean_text(values):
    return number(mean(values))


def distribution(values, percentiles=(5, 50, 95)):
    return " / ".join(number(x) for x in quantiles(values, percentiles))


def summarize(dataset, rows, hist, before, after):
    def column(name):
        return [r[name] for r in rows if r[name] is not None]

    lines = [f"### {dataset}", "", f"Successfully paired records: {len(rows):,}.", "",
             "| Variant | Beats p05 / median / p95 | Records with <3 beats | HR MAE (bpm) | HR pairs |",
             "|---|---:|---:|---:|---:|"]
    for variant, prefix in (("A0", "a0"), ("A0prime", "prime")):
        counts = column(prefix + "_count")
        errors = column(prefix + "_abs_error_bpm")
        low = sum(n < 3 for n in counts)
        lines.append(f"| {variant} | {distribution(counts)} | {low:,} ({low / len(rows):.2%}) | "
                     f"{mean_text(errors)} | {len(errors):,} |")
    common = [r for r in rows if r["a0_abs_error_bpm"] is not None and r["prime_abs_error_bpm"] is not None]
    lines += ["", f"Positive reference HR available for {len(column('reference_bpm')):,} records. "
              f"On the {len(common):,} records with HR for both variants, MAE is "
              f"{mean_text([r['a0_abs_error_bpm'] for r in common])} bpm (A0) and "
              f"{mean_text([r['prime_abs_error_bpm'] for r in common])} bpm (A0prime)."]
    # Use a discrete weighted cumulative distribution without expanding millions of word observations.
    total_words = int(hist.sum())
    weighted_mean = int(np.arange(WIDTH + 1) @ hist) / (WIDTH * total_words) if total_words else None
    word_quantiles = [np.searchsorted(hist.cumsum(), np.ceil(p * total_words)) / WIDTH
                      for p in (.5, .95)] if total_words else [None, None]
    before_all = np.concatenate(before)
    after_all = np.concatenate(after)
    available_mv = column("lead_i_qrs_mv")
    low_deltas = [r["count_delta"] for r in rows if r["lead_i_low"] == 1]
    low_fraction = f"{len(low_deltas) / len(available_mv):.2%}" if available_mv else "NA"
    units = {"MIMIC-IV-ECG": "mV", "PTB-XL": "standardized input units"}.get(dataset, "scaled input units")
    lines += ["", f"A0 padding fraction across {total_words:,} populated words: mean {number(weighted_mean)}, "
              f"median / p95 {' / '.join(map(number, word_quantiles))}. "
              f"Record fractions (median / p95) excluding empty words: "
              f"{distribution(column('a0_padding_in_words'), (50, 95))}; including empty words: "
              f"{distribution(column('a0_record_padding'), (50, 95))}.",
              "", f"Absolute baseline across {len(before_all):,} lead–beats ({units}, median / p95): "
              f"before {distribution(before_all, (50, 95))}, after {distribution(after_all, (50, 95))}.",
              "", f"Low lead-I QRS amplitude: {len(low_deltas):,} of {len(available_mv):,} evaluable records "
              f"({low_fraction}). Count difference (A0prime − A0) in this group: mean {mean_text(low_deltas)}, "
              f"p05 / median / p95 {distribution(low_deltas)}.", ""]
    return lines


def plot_record(spec, row, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    signal = load_record(spec)
    physical = signal.physical_mv is not None
    data = signal.physical_mv if physical else signal.data
    time = np.arange(data.shape[1]) / FS
    fig, axes = plt.subplots(12, 1, sharex=True, figsize=(12, 12), layout="constrained")
    try:
        for ax, name, lead in zip(axes, LEADS, data):
            ax.plot(time, lead, color="#20252d", linewidth=.65)
            for key, color, style in (("a0_indices", "#377eb8", "-"), ("prime_indices", "#e6550d", "--")):
                locations = np.array(json.loads(row[key])) / FS
                ax.vlines(locations, 0, 1, transform=ax.get_xaxis_transform(),
                          color=color, linestyle=style, linewidth=.75, alpha=.85)
            ax.set_ylabel(name, rotation=0, ha="right", va="center")
            ax.spines[["right", "top"]].set_visible(False)
        axes[-1].set_xlabel("Time (s)")
        axes[-1].set_xlim(time[0], time[-1])
        fig.suptitle(f"{spec.dataset} · {spec.record_id} · {row['unmatched_150ms']} unmatched detections "
                     f"· {'mV' if physical else 'preprocessed units'}")
        handles = [Line2D([], [], color="#377eb8", label=f"A0 ({row['a0_count']})"),
                   Line2D([], [], color="#e6550d", linestyle="--", label=f"A0prime ({row['prime_count']})")]
        axes[0].legend(handles=handles, loc="upper right", ncol=2)
        fig.savefig(target, dpi=110)
    finally:
        plt.close(fig)


def main():
    if "--phase1b" in sys.argv[1:]:
        from scripts.a0prime.phase1b import main as run_phase1b
        return run_phase1b()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/a0prime.yaml")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--limit", type=int, help="Maximum sampled records per dataset (e.g. 200 for smoke)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    paths = read_paths(args.paths)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    out = args.output_dir / "a0_vs_a0prime"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    seed = 0
    lines = ["# A0 vs A0prime preprocessing", "",
             f"Sampling seed {seed}. Requested limit per dataset: {args.limit or 'all (20,000 for MIMIC)'}.",
             "", "A0prime settings: `" + json.dumps(config, sort_keys=True) + "`.",
             "", "Counts use every detection, before sentence truncation. Detected HR is 6000 / median RR "
             "(100 Hz sample indices), defined for at least two peaks. References are PTB-XL+ 12SL heart rate "
             "and 60000 / MIMIC machine RR (ms). NA means unavailable or undefined.",
             "", "Word padding counts come from source intervals, including genuine zero-valued signal as owned. "
             "The word distribution includes populated words retained in the 256-word sentence. Record fractions "
             "show both the populated words and the full sentence including blank words.",
             "", "Baseline statistics pool absolute PR/fallback medians over all detected A0prime beats and leads "
             "before and after subtracting the per-beat offset. The after value measures centering on the estimator’s "
             "own window. Scaled inputs are reported in their native units.",
             "", "Lead-I amplitude is the median physical peak-to-peak amplitude in ±60 ms around A0prime QRS "
             "(A0 when A0prime detects none). The low-amplitude group uses <0.3 mV and excludes records "
             "without a physical waveform or measurable peaks.",
             "", "[Record CSV](a0_vs_a0prime/records.csv) · [Beat counts](a0_vs_a0prime/beat_counts.csv) · "
             "[Word padding](a0_vs_a0prime/word_padding.csv) · [Failures](a0_vs_a0prime/failures.csv)", ""]
    top, successes = [], 0
    with ExitStack() as stack:
        def table(name, fields):
            handle = stack.enter_context((out / name).open("w", newline="", encoding="utf-8"))
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            return writer

        records = table("records.csv", FIELDS)
        failures = table("failures.csv", ["dataset", "record_id", "phase", "error"])
        ranked = table("top20.csv", ["rank", "dataset", "record_id", "unmatched_150ms", "a0_count", "prime_count", "plot"])
        counts = table("beat_counts.csv", ["dataset", "variant", "count", "records"])
        padding = table("word_padding.csv", ["dataset", "padded_samples", "fraction", "populated_words"])
        for dataset in dict.fromkeys(args.datasets):
            limit = min(args.limit or 20000, 20000) if dataset == "MIMIC-IV-ECG" else args.limit
            try:
                specs = list(iter_records(dataset, paths, limit=limit, seed=seed))
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures.writerow(dict(dataset=dataset, record_id="", phase="manifest", error=error))
                lines += [f"### {dataset}", "", f"Unavailable: {error}", ""]
                print(f"{dataset}: {error}", flush=True)
                continue
            rows, before, after = [], [], []
            hist = np.zeros(WIDTH + 1, dtype=np.int64)
            print(f"{dataset}: comparing {len(specs):,} records with {args.workers} workers", flush=True)
            with mp.Pool(args.workers, initializer=setup_tokenizers, initargs=(config,)) as pool:
                for spec, output in zip(specs, pool.imap(compare_record, specs, chunksize=16)):
                    if isinstance(output, str):
                        failures.writerow(dict(dataset=dataset, record_id=spec.record_id, phase="compare", error=output))
                        continue
                    row, word_hist, before_offsets, after_offsets = output
                    records.writerow(row)
                    hist += word_hist
                    before.append(before_offsets)
                    after.append(after_offsets)
                    rows.append(row)
                    key = (-row["unmatched_150ms"], -abs(row["count_delta"]), dataset, str(spec.record_id))
                    if len(top) < 20 or key < top[-1][0]:
                        top.append((key, spec, row))
                        top.sort(key=lambda item: item[0])
                        del top[20:]
            if rows:
                lines.extend(summarize(dataset, rows, hist, before, after))
                for variant, field in (("A0", "a0_count"), ("A0prime", "prime_count")):
                    for n, n_records in sorted(Counter(r[field] for r in rows).items()):
                        counts.writerow(dict(dataset=dataset, variant=variant, count=n, records=n_records))
                for n in np.flatnonzero(hist):
                    padding.writerow(dict(dataset=dataset, padded_samples=n, fraction=n / WIDTH, populated_words=hist[n]))
            else:
                lines.extend([f"### {dataset}", "", "No successful pairs.", ""])
            lines += [f"Selected: {len(specs):,}. Failed and skipped: {len(specs) - len(rows):,}.", ""]
            print(f"{dataset}: {len(rows):,} paired / {len(specs):,} selected", flush=True)
            successes += len(rows)
        lines += ["## Records with the largest detection disagreement", "",
                  "Ranking uses the number of detections without a one-to-one match within ±150 ms, "
                  "then absolute count difference, dataset and record ID. [Record IDs and plots](a0_vs_a0prime/top20.csv).", "",
                  "| Rank | Dataset / plot | Unmatched | A0 | A0prime |", "|---:|---|---:|---:|---:|"]
        for rank, (_, spec, row) in enumerate(top, start=1):
            target = figs / f"rank_{rank:02d}.png"
            label = spec.dataset
            relative_plot = ""
            try:
                plot_record(spec, row, target)
                relative_plot = str(target.relative_to(out))
                label = f"[{label}]({target.relative_to(args.output_dir)})"
            except Exception as exc:
                failures.writerow(dict(dataset=spec.dataset, record_id=spec.record_id, phase="plot", error=str(exc)))
                label += " (plot failed)"
            ranked.writerow(dict(rank=rank, dataset=spec.dataset, record_id=spec.record_id,
                                 unmatched_150ms=row["unmatched_150ms"], a0_count=row["a0_count"],
                                 prime_count=row["prime_count"], plot=relative_plot))
            lines.append(f"| {rank} | {label} | {row['unmatched_150ms']} | {row['a0_count']} | {row['prime_count']} |")
    report = args.output_dir / "a0_vs_a0prime.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(report, flush=True)
    return 0 if successes else 1


if __name__ == "__main__":
    raise SystemExit(main())
