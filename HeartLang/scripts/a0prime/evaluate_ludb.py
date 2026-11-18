"""Evaluate the three tokenizers against joint LUDB QRS boundaries and lead II peaks."""
import argparse
import csv
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import wfdb
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from QRSTokenizer import QRSTokenizer
from a0prime_tokenizer import rail_fractions
from scripts.a0prime.datasets_io import _downsample, _bandpass
from scripts.a0prime.phase1b_metrics import match_pairs

LEADS = ["i", "ii", "iii", "avr", "avl", "avf"] + [f"v{i}" for i in range(1, 7)]
VARIANTS = ["A0", "A0prime", "A0prime_v2"]
TOLERANCES = [150, 50]


def delineations(annotation):
    """Return actual QRS onset / apex / offset in 500 Hz coordinates; omit absent boundaries."""
    samples, labels = annotation.sample, annotation.symbol
    return [(int(samples[i - 1]) if i and labels[i - 1] == "(" else None, int(samples[i]),
             int(samples[i + 1]) if i + 1 < len(labels) and labels[i + 1] == ")" else None)
            for i, wave in enumerate(labels) if wave == "N"]


def reference(annotations):
    ref = np.array([q for _, q, _ in delineations(annotations["ii"])], dtype=int)
    if not len(ref):
        raise ValueError("no lead-II QRS annotations")
    starts = [[] for _ in ref]
    ends = [[] for _ in ref]
    extra, total = 0, 0
    for annotation in annotations.values():
        events = delineations(annotation)
        pairs = match_pairs(ref, [event[1] for event in events], 75)
        extra += len(events) - len(pairs)
        total += len(events)
        for i, j in pairs:
            left, _, right = events[j]
            if left is not None:
                starts[i].append(left)
            if right is not None:
                ends[i].append(right)
    if not all(starts) or not all(ends):
        raise ValueError("no observed boundary across leads for a lead-II beat")
    bounds = np.array([(min(s), max(e)) for s, e in zip(starts, ends)])
    # The II-labelled span includes annotated P/T context when available. Extend
    # to the fused boundaries for the same first/last II beat, never to an
    # extra beat annotated only in another lead beyond the II reference.
    span = (min(int(annotations["ii"].sample[0]), int(bounds[0, 0])),
            max(int(annotations["ii"].sample[-1]), int(bounds[-1, 1])))
    return ref, bounds, span, extra, total


def prepare(path):
    data, fields = wfdb.rdsamp(str(path))
    names = [ch.lower() for ch in fields["sig_name"]]
    if fields["fs"] != 500 or sorted(names) != sorted(LEADS) or any(u.lower() != "mv" for u in fields["units"]):
        raise ValueError("expected 500 Hz, 12 named leads, physical units mV")
    order = [names.index(x) for x in LEADS]
    raw = data.T.copy()
    invalid = (~np.isfinite(raw)).mean(axis=1)[order]
    saturation = rail_fractions(raw)[order]
    # Same sequential per-lead NaN rule as the upstream MIMIC preparer.
    for lead in raw:
        for i in np.flatnonzero(np.isnan(lead)):
            window = lead[max(0, i-6):i+7]
            valid = window[~np.isnan(window)]
            lead[i] = valid.mean() if len(valid) else 0.
    return _bandpass(_downsample(raw)[order]), invalid, saturation


def score(ref, bounds, det, tol_ms):
    pairs = match_pairs(ref, det, tol_ms // 2)
    ri, di = pairs.T
    deltas = (det[di] - ref[ri]) * 2  # exact milliseconds on the source 500 Hz grid
    in_matched = (bounds[ri, 0] <= det[di]) & (det[di] <= bounds[ri, 1])
    inside_any = np.any((det[:, None] >= bounds[:, 0]) & (det[:, None] <= bounds[:, 1]), axis=1)
    tp = len(ri)
    return {"tp": tp, "fp": len(det)-tp, "fn": len(ref)-tp,
            "f1": 2*tp/(len(ref)+len(det)), "inside_any": int(inside_any.sum()),
            "inside_matched": int(in_matched.sum()),
            "offset_ms": deltas.tolist(), "offset_std_ms": float(np.std(deltas)) if tp >= 2 else None}


def evaluate(name, root, config):
    path = root / name
    annotations = {ch: wfdb.rdann(str(path), ch) for ch in LEADS}
    ref, bounds, span, extra, total = reference(annotations)
    ecg, missing, saturation = prepare(path)
    peaks, metrics = {}, {}
    for variant in VARIANTS:
        tok = QRSTokenizer(100, 256, 96, "", "", list(range(12)), tokenizer_variant=variant, config=config)
        found = np.asarray(tok.tokenize_record(ecg, missing, saturation)["qrs_indices"], dtype=int)*5
        det = found[(span[0] <= found) & (found <= span[1])]
        peaks[variant] = det.tolist()
        metrics[variant] = {ms: score(ref, bounds, det, ms) for ms in TOLERANCES}
    return {"name": name, "ref": ref.tolist(), "bounds": bounds.tolist(), "span": span,
            "extra_lead_marks": extra, "all_lead_marks": total, "peaks": peaks, "scores": metrics}


def safe_evaluate(name, root, config):
    try:
        return evaluate(name, root, config)
    except Exception as e:
        return {"name": name, "error": f"{type(e).__name__}: {e}"}


def plot(row, root, target):
    import matplotlib.pyplot as plt
    ecg, _, _ = prepare(root / row["name"])
    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(12, 7), constrained_layout=True,
                            gridspec_kw={"height_ratios": [1, 1, 1, .8]})
    try:
        for ax, ch in zip(axs[:3], ("i", "ii", "v2")):
            ax.plot(np.arange(ecg.shape[1])/100, ecg[LEADS.index(ch)], lw=.8, color="#17232d")
            ax.set_ylabel(ch.upper()+" (mV)")
        t0, t1 = np.asarray(row["span"])/500
        for ax in axs:
            ax.axvspan(0, t0, color="#eeeeee")
            ax.axvspan(t1, 10, color="#eeeeee")
            for a,b in row["bounds"]:
                ax.axvspan(a/500,b/500,color="#9fc5b0",alpha=.40)
            for q in row["ref"]:
                ax.axvline(q/500, color="#147642", lw=.65)
        for i, (v,c) in enumerate(zip(VARIANTS, ("#4575b4","#d55e00","#7b3294"))):
            axs[-1].plot(np.asarray(row["peaks"][v])/500, np.full(len(row["peaks"][v]), i),
                         marker="|", markersize=12, ls="none", color=c, markeredgewidth=2)
        axs[-1].set(yticks=range(3), yticklabels=VARIANTS, ylim=(-.6,2.6), xlabel="Time (s)", xlim=(0,10))
        fig.suptitle(f"LUDB {row['name']} · green band: fused QRS · green line: lead II apex · grey: outside scoring interval")
        fig.savefig(target, dpi=105)
    finally:
        plt.close(fig)


def write_csv(path, fields, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quartiles(v):
    return np.percentile(v, [25,50,75]).tolist() if len(v) else [None]*3


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=Path, default=ROOT/"configs/paths.yaml")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/a0prime.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"reports/a0prime_phase1b/ludb")
    parser.add_argument("--workers", type=int, default=4)
    args=parser.parse_args()
    settings=yaml.safe_load(args.paths.read_text())["LUDB"]
    root=(args.paths.resolve().parent / Path(settings["root"]).expanduser()).resolve()
    config=yaml.safe_load(args.config.read_text()) or {}
    out=args.output_dir
    (out/"figures").mkdir(parents=True,exist_ok=True)
    records=(root/"RECORDS").read_text().splitlines()
    with Pool(args.workers) as pool:
        results=pool.map(partial(safe_evaluate,root=root,config=config), records)
    errors=[r for r in results if "error" in r]
    write_csv(out/"failures.csv", ["name","error"], errors)
    good=[r for r in results if "error" not in r]
    if not good:
        raise RuntimeError(f"All LUDB records failed; see {out/'failures.csv'}")
    fields=["record","variant","tolerance_ms","n_reference","n_detected","span_500hz",
            "ref_500hz","bounds_500hz","detections_500hz","tp","fp","fn","f1","inside_any","inside_matched",
            "offset_ms","offset_std_ms"]
    rows=[]
    rankings=[]
    chosen={}
    summaries={}
    for variant in VARIANTS:
        for ms in TOLERANCES:
            scores=[r["scores"][variant][ms] for r in good]
            tp,fp,fn=(sum(s[k] for s in scores) for k in ("tp","fp","fn"))
            offsets=[x for s in scores for x in s["offset_ms"]]
            std=[s["offset_std_ms"] for s in scores if s["offset_std_ms"] is not None]
            summaries[f"{variant}_{ms}"]={
                "tp":tp,"fp":fp,"fn":fn,"se":tp/(tp+fn), "ppv":tp/(tp+fp) if tp+fp else None,
                "f1":2*tp/(2*tp+fp+fn),"offset_quartiles_ms":quartiles(offsets),
                "within_record_std_quartiles_ms":quartiles(std),"n_with_std":len(std),
                "inside_any_fraction":sum(s["inside_any"] for s in scores)/(tp+fp) if tp+fp else None,
                "inside_matched_fraction":sum(s["inside_matched"] for s in scores)/tp if tp else None}
            for r,s in zip(good,scores):
                rows.append(dict(record=r["name"],variant=variant,tolerance_ms=ms,n_reference=len(r["ref"]),
                                n_detected=len(r["peaks"][variant]),span_500hz=json.dumps(r["span"]),
                                ref_500hz=json.dumps(r["ref"]),bounds_500hz=json.dumps(r["bounds"]),
                                detections_500hz=json.dumps(r["peaks"][variant]),**s))
            for sign,direction in ((-1,"best"),(1,"worst")):
                ordered=sorted(good,key=lambda r:(sign*r["scores"][variant][ms]["f1"], int(Path(r["name"]).name)))
                for rank,r in enumerate(ordered[:3],1):
                    target=f"figures/record_{Path(r['name']).name}.png"
                    chosen[target]=r
                    rankings.append(dict(variant=variant,tolerance_ms=ms,selection=direction,rank=rank,
                                         record=r["name"],f1=r["scores"][variant][ms]["f1"],plot=target))
    write_csv(out/"records.csv",fields,rows)
    write_csv(out/"ranked.csv",["variant","tolerance_ms","selection","rank","record","f1","plot"],rankings)
    for dest,r in chosen.items(): plot(r,root,out/dest)
    summary={"records":len(good),"errors":len(errors),"reference_beats":sum(len(r["ref"]) for r in good),
             "lead_qrs_annotations":sum(r["all_lead_marks"] for r in good),
             "unassigned_lead_marks":sum(r["extra_lead_marks"] for r in good),"figure_count":len(chosen),
             "metrics":summaries}
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary),flush=True)
    if errors: raise SystemExit(1)


if __name__=="__main__":
    main()
