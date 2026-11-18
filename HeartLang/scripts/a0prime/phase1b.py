"""Three-detector comparison on fixed inputs; all outputs stay under the chosen dataset folder."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from QRSTokenizer import QRSTokenizer
from a0prime_tokenizer import spatial_detection, spatial_energy, v2_detection_from_energy
from scripts.a0prime import datasets_io
from scripts.a0prime.phase1b_metrics import PAIRS, VARIANTS, dist, gates, pair_metrics, record_metrics, summarize

ROOT = Path(__file__).resolve().parents[2]
SLUG = {"MIMIC-IV-ECG": "mimic", "CPSC2018": "cpsc2018", "CSN": "csn", "PTB-XL": "ptbxl"}
MODEL = {}


def init(config, v2_config):
    for variant in VARIANTS:
        MODEL[variant] = QRSTokenizer(100, 256, 96, "", "", list(range(12)), tokenizer_variant=variant,
                                      config=v2_config if variant == "A0prime_v2" else config)


def compare(spec):
    try:
        source = datasets_io.load_record(spec)
        signal = source.data
        old, energy, used = spatial_detection(signal, 100, MODEL["A0prime"].config,
                                              source.nan_fraction, source.saturation_fraction)
        v2 = v2_detection_from_energy(energy, 100, MODEL["A0prime_v2"].config, original_indices=old)
        peaks = dict(zip(VARIANTS, (MODEL["A0"].qrs_detection(signal), old, v2)))
        peaks = {key: np.asarray(val, dtype=np.int64) for key, val in peaks.items()}
        duration = min(500, signal.shape[1]) if spec.dataset == "CPSC2018" else signal.shape[1]
        reference = spec.reference_bpm
        if reference is not None and (not np.isfinite(reference) or reference <= 0):
            reference = None
        base = dict(dataset=spec.dataset, record_id=str(spec.record_id), split=spec.split, used_leads=int(used),
                    total_samples=signal.shape[1], evaluated_samples=duration, reference_bpm=reference)
        records, counted = {}, {}
        for variant, values in peaks.items():
            metrics, counted[variant] = record_metrics(values, signal.shape[1], duration, reference)
            # In context-filled words A0prime/v2 retain geometric ownership but only blank words use zero fills.
            metrics["zero_filled_samples"] = (metrics["strict_zero_padding_samples"] if variant == "A0"
                                               else metrics["blank_words"] * 96)
            metrics["zero_filled_fraction"] = metrics["zero_filled_samples"] / (256 * 96)
            metrics.pop("strict_zero_padding_samples")
            records[variant] = dict(base, variant=variant, **metrics)
        pairs = {(a, b): pair_metrics(counted[a], counted[b]) for a, b in PAIRS}
        return records, pairs, {key: val.tolist() for key, val in peaks.items()}
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"


def draw(task):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    spec, peaks, target = task
    try:
        source = datasets_io.load_record(spec)
        signal = source.data
        energy, _ = spatial_energy(signal, 100, MODEL["A0prime"].config,
                                   source.nan_fraction, source.saturation_fraction)
        layers = [signal[0], signal[1], signal[7], np.sqrt(energy)]
        names = ["I", "II", "V2", "Magnitude"]
        colors = ("#2064b0", "#cc5b13", "#217744")
        fig, axes = plt.subplots(4, 1, figsize=(11, 6), sharex=True, layout="constrained")
        for ax, values, name in zip(axes, layers, names):
            time = np.arange(len(values)) / 100
            ax.plot(time, values, color="#283038", linewidth=.7)
            for variant, color, marker in zip(VARIANTS, colors, ("o", "s", "^")):
                loc = np.asarray(peaks[variant], dtype=np.int64)
                ax.plot(loc/100, values[loc], marker=marker, markeredgecolor=color, markerfacecolor="none",
                        linestyle="none", markersize={"o": 7, "s": 5, "^": 3.5}[marker], markeredgewidth=1)
            if spec.dataset == "CPSC2018":
                ax.axvspan(5, time[-1], color="0.88", zorder=-2)
            ax.set_ylabel(name)
            ax.grid(axis="x", alpha=.15)
        axes[-1].set_xlabel("Time (s)")
        axes[-1].set_xlim(0, time[-1])
        units = "mV" if spec.dataset == "MIMIC-IV-ECG" else "prepared units"
        fig.suptitle(f"{spec.dataset} · {spec.record_id} · leads in {units}, magnitude in normalized units")
        handles = [Line2D([], [], color=c, marker=m, markerfacecolor="none", linestyle="none", label=v)
                   for v, c, m in zip(VARIANTS, colors, ("o", "s", "^"))]
        axes[0].legend(handles=handles, loc="upper right", ncol=3, fontsize=8)
        fig.savefig(target, dpi=95)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    finally:
        plt.close("all")
    return None


class Csv:
    """Stream CSVs with field order from the first row, or a fixed empty-table schema."""
    def __init__(self, path, fields=None):
        self.handle = path.open("w", newline="", encoding="utf-8")
        self.writer = None
        if fields:
            self._start(fields)

    def _start(self, fields):
        self.writer = csv.DictWriter(self.handle, fieldnames=fields)
        self.writer.writeheader()

    def append(self, row):
        if self.writer is None:
            self._start(list(row))
        self.writer.writerow(row)

    def close(self):
        self.handle.close()


def original_reference(source, specs, limit):
    with (source / "records.csv").open() as file:
        reference = {r["record_id"]: (json.loads(r["a0_indices"]), json.loads(r["prime_indices"]))
                     for r in csv.DictReader(file) if r["dataset"] == "MIMIC-IV-ECG"}
    ids = {str(spec.record_id) for spec in specs}
    if len(reference) != 20000 or not ids.issubset(reference) or (limit is None and ids != reference.keys()):
        raise ValueError("Selected MIMIC cohort differs from the previous phase-1 20,000 records")
    with (source / "top20.csv").open() as file:
        ranked = {r["record_id"]: int(r["rank"]) for r in csv.DictReader(file)
                  if r["dataset"] == "MIMIC-IV-ECG" and int(r["rank"]) in (1, 2, 15)}
    if set(ranked.values()) != {1, 2, 15}:
        raise ValueError("Original ranks 1, 2, and 15 were not found")
    return reference, ranked


def draw_histograms(hist, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 6), layout="constrained")
    bins = np.arange(-150, 151, 10)
    for ax, pair in zip(axes, PAIRS):
        ax.bar(bins, [hist[pair][int(ms)] for ms in bins], width=9, color="#3268a4")
        ax.set_ylabel("Matched beats")
        ax.set_title(f"{pair[1]} − {pair[0]}", fontsize=10)
    axes[-1].set_xlabel("Signed location difference (ms)")
    fig.savefig(target, dpi=120)
    plt.close(fig)


def run_dataset(args, dataset, paths, old_config, v2_config):
    dest = args.output_dir / SLUG[dataset]
    figs = dest / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    limit = args.limit
    if dataset == "MIMIC-IV-ECG":
        specs = list(datasets_io.iter_records(dataset, paths, limit=limit or 20000, seed=0))
        previous, ranked = original_reference(args.phase1_records, specs, limit)
    else:
        specs = list(datasets_io.iter_prepared_records(dataset, paths, limit=limit, seed=0, category=args.ptb_category))
        previous, ranked = {}, {}
    if len({str(s.record_id) for s in specs}) != len(specs):
        raise ValueError("Duplicate record IDs within a single compared cohort")
    records_csv = Csv(dest / "records.csv")
    pairs_csv = Csv(dest / "pairs.csv")
    phase_csv = Csv(dest / "phase_records.csv", ["dataset", "record_id", "left", "right", "left_count", "right_count",
        "matches", "unmatched", "unmatched_fraction", "phase", "matched_signed_median_ms", "matched_abs_median_ms",
        "nearest_signed_median_ms", "figure"])
    fail_csv = Csv(dest / "failures.csv", ["dataset", "record_id", "stage", "error"])
    plot_csv = Csv(dest / "figures.csv", ["dataset", "record_id", "phase_pairs", "phase1_rank", "figure"])
    rows = {v: [] for v in VARIANTS}
    hist = {k: Counter() for k in PAIRS}
    phase_offsets = {k: [] for k in PAIRS}
    plots = []
    preview = []
    failures = plots_failed = drift = 0
    print(f"{dataset}: comparing {len(specs):,} selected records", flush=True)
    try:
        with mp.Pool(args.workers, initializer=init, initargs=(old_config, v2_config)) as pool:
            for spec, result in zip(specs, pool.imap(compare, specs, chunksize=20)):
                record_id = str(spec.record_id)
                if isinstance(result, str):
                    failures += 1
                    fail_csv.append(dict(dataset=dataset, record_id=record_id, stage="compare", error=result))
                    continue
                record, pair_result, peaks = result
                if previous and (peaks["A0"], peaks["A0prime"]) != previous[record_id]:
                    drift += 1
                    fail_csv.append(dict(dataset=dataset, record_id=record_id, stage="phase1_equivalence",
                                         error="A0 or A0prime differs from the previous record-level peak list"))
                for variant in VARIANTS:
                    records_csv.append(dict(record[variant], full_indices=json.dumps(peaks[variant], separators=(",", ":"))))
                    rows[variant].append(record[variant])
                phase = []
                rank = ranked.get(record_id)
                name = hashlib.sha256((dataset + "/" + record_id).encode()).hexdigest()[:24] + ".png"
                rel = "figures/" + name
                for (a,b), (row, deltas) in pair_result.items():
                    pair = dict(dataset=dataset, record_id=record_id, left=a, right=b, **row)
                    pairs_csv.append(pair)
                    hist[(a,b)].update(deltas.tolist())
                    if row["phase"]:
                        phase.append(a + "/" + b)
                        phase_offsets[(a,b)].append(row["matched_signed_median_ms"])
                        phase_csv.append(dict(pair, figure=rel))
                if phase or rank:
                    plots.append((spec, peaks, figs / name))
                    preview.append(dict(dataset=dataset, record_id=record_id, phase_pairs="|".join(phase),
                                        phase1_rank=rank, figure=rel))
            print(f"{dataset}: {len(rows['A0'])} paired; rendering {len(plots)} figures", flush=True)
            for meta, error in zip(preview, pool.imap(draw, plots, chunksize=1)):
                if error:
                    plots_failed += 1
                    fail_csv.append(dict(dataset=dataset, record_id=meta["record_id"], stage="plot", error=error))
                else:
                    plot_csv.append(meta)
    finally:
        for table in (records_csv, pairs_csv, phase_csv, fail_csv, plot_csv):
            table.close()
    with (dest / "matched_offsets_10ms.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["left", "right", "right_minus_left_ms", "matches"])
        for a,b in PAIRS:
            for milliseconds in range(-150, 151, 10):
                w.writerow([a, b, milliseconds, hist[(a,b)][milliseconds]])
    draw_histograms(hist, dest / "matched_offsets_10ms.png")
    variants = {key: summarize(items) for key, items in rows.items()}
    for variant, summary in variants.items():
        summary["zero_filled_fraction"] = dist(r["zero_filled_fraction"] for r in rows[variant])
    both_hr = [triple for triple in zip(*(rows[v] for v in VARIANTS))
               if all(r["hr_abs_error_bpm"] is not None for r in triple)]
    summary = dict(dataset=dataset, ptb_category=args.ptb_category if dataset == "PTB-XL" else None,
        selected=len(specs), compared=len(rows["A0"]), failed=failures, plots_requested=len(plots),
        plots_written=len(plots)-plots_failed, plots_failed=plots_failed, phase1_peak_mismatches=drift,
        phase1_cohort_verified=bool(previous), reference_coverage=sum(r["reference_bpm"] is not None for r in rows["A0"]),
        low_valid_leads=sum(r["used_leads"] == 0 for r in rows["A0"]),
        split_counts=dict(Counter(r["split"] for r in rows["A0"])),
        cohort_sha256=hashlib.sha256("\n".join(str(s.record_id) for s in specs).encode()).hexdigest(),
        signal_units="mV" if dataset=="MIMIC-IV-ECG" else "prepared units",
        variants=variants, common_hr_mae={v: dist(row[i]["hr_abs_error_bpm"] for row in both_hr)
                                         for i,v in enumerate(VARIANTS)},
        pairs={a+"/"+b: dict(phase_records=len(phase_offsets[(a,b)]),
                             phase_matched_median_ms=dist(phase_offsets[(a,b)]),
                             histogram_ms=dict(sorted(hist[(a,b)].items()))) for a,b in PAIRS},
        gates=gates(variants) if dataset == "MIMIC-IV-ECG" else None, config=v2_config)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{dataset}: {dest/'summary.json'}", flush=True)
    return bool(rows["A0"]) and not (plots_failed or drift or failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1b", action="store_true")
    parser.add_argument("--datasets", choices=SLUG, nargs="+", default=list(SLUG))
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/a0prime.yaml")
    parser.add_argument("--v2-config", type=Path, help="Optional separate v2 config; defaults to --config")
    parser.add_argument("--phase1-records", type=Path, default=ROOT / "reports/a0_vs_a0prime")
    parser.add_argument("--ptb-category", default="all")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/a0prime_phase1b")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    paths = datasets_io.read_paths(args.paths)
    old_config = yaml.safe_load(args.config.read_text()) or {}
    v2_config = yaml.safe_load((args.v2_config or args.config).read_text()) or {}
    results = [run_dataset(args, dataset, paths, old_config, v2_config) for dataset in dict.fromkeys(args.datasets)]
    return 0 if all(results) else 1
