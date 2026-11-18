"""Replay the pre-v2 MIMIC failures and inspect the actual WFDB decision thresholds."""
import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from a0prime_tokenizer import _SpatialXQRS, load_prime_config, spatial_energy, v2_detection_from_energy
from scripts.a0prime.datasets_io import iter_records, load_record, read_paths

FS = 100


class TracedXQRS(_SpatialXQRS):
    """Observe WFDB decisions; two optional calibration controls are diagnostic only."""
    def __init__(self, input_signal, *, edge_samples=0, scaled_default=False):
        super().__init__(input_signal, FS)
        self.edge_samples = edge_samples
        self.scaled_default = scaled_default
        self.decisions = []

    def _set_default_init_params(self):
        super()._set_default_init_params()
        if self.scaled_default and self.n_peaks_i:
            amp = np.percentile(self.sig_i[self.peak_inds_i], 75)
            self._set_init_params(qrs_amp_recent=amp, noise_amp_recent=amp / 10,
                                  rr_recent=self.rr_init, last_qrs_ind=0)

    def _learn_init_params(self, n_calib_beats=8):
        pad = self.edge_samples
        full = self.sig_f, self.sig_i, self.sig_len
        try:
            if pad:
                # Calibrate on the interior of the same full-length transforms.
                self.sig_f, self.sig_i = self.sig_f[pad:-pad], self.sig_i[pad:-pad]
                self.sig_len = len(self.sig_i)
            super()._learn_init_params(n_calib_beats)
        finally:
            self.sig_f, self.sig_i, self.sig_len = full
        if pad and self.learned_init_params:
            self.last_qrs_ind = min(0, self.last_qrs_ind + pad)
        self.initial_threshold = self.qrs_thr

    def _is_qrs(self, peak_num, backsearch=False):
        threshold = self.qrs_thr / 2 if backsearch else self.qrs_thr
        accepted = super()._is_qrs(peak_num, backsearch)
        self.decisions.append((int(self.peak_inds_i[peak_num]), float(threshold),
                               bool(backsearch), bool(accepted)))
        return accepted


def trace(input_signal, **kwargs):
    detector = TracedXQRS(input_signal, **kwargs)
    detector.detect(verbose=False)
    return detector


def replay(task):
    spec, original_peaks, a0_count, cfg, save_trace = task
    src = load_record(spec)
    energy, used = spatial_energy(src.data, FS, cfg, src.nan_fraction, src.saturation_fraction)
    ordinary = trace(energy)
    original = ordinary.qrs_inds.astype(int)
    if original.tolist() != original_peaks:
        raise ValueError(f"{spec.record_id}: current raw replay differs from original MIMIC CSV")
    magnitude = np.sqrt(energy)
    after = ordinary.sig_i[int(original[-1]) + ordinary.ref_period + 1:]
    row = dict(record_id=spec.record_id, a0_count=a0_count, original_count=len(original),
               original_peaks=json.dumps(original_peaks), used_leads=used,
               original_last=int(original[-1]), max_energy_index=int(np.argmax(energy)),
               original_learned=int(ordinary.learned_init_params),
               initial_threshold=ordinary.initial_threshold, final_threshold=ordinary.qrs_thr,
               max_remaining_over_final=(np.max(after) / ordinary.qrs_thr if after.size else None))
    controls = [("sqrt", magnitude, {}),
                ("scaled_default", energy, {"scaled_default": True}),
                ("interior_calibration", energy, {"edge_samples": FS // 2}),
                ("bounded_sqrt", np.minimum(magnitude, np.percentile(magnitude, cfg.recovery_cap_percentile)), {})]
    for label, input_signal, kw in controls:
        detector = trace(input_signal, **kw)
        row[label + "_count"] = len(detector.qrs_inds)
        row[label + "_learned"] = int(detector.learned_init_params)
    v2 = v2_detection_from_energy(energy, FS, cfg, original)
    row["v2_count"] = len(v2)
    payload = (energy, ordinary.sig_i, ordinary.decisions, original, v2) if save_trace else None
    return row, payload


def plot_trace(dest, number, row, payload):
    import matplotlib.pyplot as plt
    energy, mwi, decisions, original, v2 = payload
    t = np.arange(len(energy)) / FS
    with (dest / f"trace_{number:02d}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_sample", "tested_threshold", "is_backsearch", "accepted"])
        writer.writerows(decisions)
    forward = [item for item in decisions if not item[2]]
    x = np.array([item[0] for item in forward])
    thr = np.array([item[1] for item in forward])
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(11, 7), constrained_layout=True)
    fig.suptitle(f"Case {number}   ·   Original XQRS calibration: " +
                 ("learned" if row["original_learned"] else "defaults"))
    axes[0].plot(t, energy, lw=.8, color="#144b67")
    axes[0].set_ylabel("XQRS input\nspatial energy")
    axes[1].plot(t, mwi, lw=.8, color="#144b67", label="squared Ricker output")
    axes[1].step(t[x], thr, where="pre", color="#ae391c", label="tested forward threshold")
    back = [(i, threshold) for i, threshold, retry, _ in decisions if retry]
    if back:
        bx, by = np.array(back).T
        axes[1].scatter(bx/FS, by, s=4, alpha=.45, color="#917116", label="tested backsearch threshold")
    axes[1].scatter(t[original], mwi[original], s=19, color="#202628", label="accepted MWI maxima")
    axes[1].set_yscale("symlog", linthresh=max(1e-12, np.max(mwi)*1e-6))
    axes[1].set_ylabel("MWI and threshold\n(symlog)")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].eventplot([original / FS, v2 / FS], lineoffsets=[1, 0],
                      linelengths=.65, colors=["#ae391c","#137258"])
    axes[2].set_yticks([1,0], labels=["A0prime","A0prime_v2"])
    axes[2].set(xlabel="time (s)", ylim=(-.6,1.6), xlim=(0, len(t)/FS))
    fig.savefig(dest / f"case_{number:02d}.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=ROOT/"configs/paths.yaml")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/a0prime.yaml")
    parser.add_argument("--records", type=Path, default=ROOT/"reports/a0_vs_a0prime/records.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"reports/a0prime_phase1b/early_stop")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    frame = pd.read_csv(args.records, dtype={"record_id": str})
    frame = frame.loc[frame.dataset == "MIMIC-IV-ECG"]
    specs = list(iter_records("MIMIC-IV-ECG", read_paths(args.paths), limit=20000, seed=0))
    if len(frame) != 20000 or set(frame.record_id) != {s.record_id for s in specs}:
        parser.error("expected the original 20,000 MIMIC records at seed 0")
    by_id = {s.record_id: s for s in specs}
    cases = frame.loc[frame.prime_count.isin([1,2]) & (frame.a0_count >= 8)]
    if len(cases) < 3:
        parser.error("fewer than 3 qualifying records")
    # Deterministic first, middle, last in original CSV order; no reference-HR selection.
    chosen = [0, len(cases) // 2, len(cases) - 1]
    cfg = load_prime_config("A0prime_v2", yaml.safe_load(args.config.read_text()))
    tasks = [(by_id[r.record_id], json.loads(r.prime_indices), r.a0_count, cfg, i in chosen)
             for i, r in enumerate(cases.itertuples())]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with mp.Pool(args.workers) as pool:
        for i, (row, payload) in enumerate(pool.imap(replay, tasks)):
            row["figure"] = ""
            if payload is not None:
                k = chosen.index(i) + 1
                plot_trace(args.output, k, row, payload)
                row["figure"] = f"case_{k:02d}.png"
            rows.append(row)
    data = pd.DataFrame(rows)
    data.to_csv(args.output/"cases.csv", index=False)
    columns = ["original", "sqrt", "scaled_default", "interior_calibration", "bounded_sqrt"]
    summary = ["# MIMIC dropout replay", "",
               f"Reproduced {len(data)} records with 1 or 2 A0prime detections and at least 8 A0 detections. "
               "The figures show the first, middle and last such rows in original CSV order. "
               "All controls replay raw data with shared lead eligibility and normalization. "
               "Candidate rows were selected without the machine heart-rate reference.", "",
               "| XQRS control | Learned initial threshold | Recovered at least 3 detections |",
               "|---|---:|---:|"]
    for key in columns:
        summary.append(f"| {key} | {data[key + '_learned'].sum()} | {(data[key + '_count'] >= 3).sum()} |")
    summary += ["", f"{(data.original_last < 500).sum()} original records ended detection before 5 s. "
                f"For {(data.max_remaining_over_final <= .5).sum()} records every remaining MWI sample outside "
                "the final refractory period was at or below half the final threshold. "
                f"{((data.max_energy_index < 50) | (data.max_energy_index >= 950)).sum()} maximum-energy "
                "transients lay in the first or last 0.5 s.", "",
                "The scaled-default control initializes QRS amplitude from the 75th percentile of MWI "
                "candidate amplitudes only on failed calibration. The interior control excludes the first "
                "and last 0.5 s only during calibration. Bounded sqrt caps spatial magnitude at its "
                f"{cfg.recovery_cap_percentile:g}th percentile. Recovered beat counts describe behavior, "
                "not beat-level ground truth. The separate paired report evaluates all prespecified gates."]
    (args.output/"summary.md").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
