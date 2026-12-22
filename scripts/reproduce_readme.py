"""Check that the README results match the published aggregates, or rebuild them from local experiment summaries."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from readme_detection import FIELDS as DETECTION_FIELDS, detection_rows


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("docs/results")
PROBE_TABLE = "reports/artifacts/heartlang-a0prime-v2/linear_probe_comparison.csv"
CLINICAL = "HeartLang/reports/interpbench/"
TASKS = {
    "ptb_super": "PTB-XL superclass", "ptb_sub": "PTB-XL subclass",
    "ptb_form": "PTB-XL form", "ptb_rhythm": "PTB-XL rhythm",
    "cpsc2018": "CPSC2018", "csn": "CSN",
}
CSV_TASK_ORDER = ("cpsc2018", "csn", "ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm")
PROBE_FIELDS = ("task", "train_percent", "a0_mean", "a0_sd", "v2_own_mean", "v2_own_sd",
                "ensemble_delta", "paired_delta_ci_lower", "paired_delta_ci_upper", "test_records",
                "evaluated_labels", "resamples", "defined_resamples")
MODELS = ("heartlang_a0", "heartlang_v2own", "heartlang_random_a0", "heartlang_random_v2own")
CLINICAL_FIELDS = ("model", "auc", "ci_low", "ci_high", "cells")
ARMS = ("vq_a0", "vq_v2", "axes_a0", "axes_v2")


def archived_source(name, manifest):
    record = manifest[name]
    data = (ROOT / record["file"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Archived source SHA-256 differs for {name}")
    return data.decode("utf-8")


def diagnostic_json_rows(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    provenance = report["provenance"]
    if (report["budget"] != "full_ep30" or provenance["bootstrap_seed"] != 0
            or provenance["bootstrap_replicates"] != 2000 or provenance["primary_positive_cutoff"] != 10
            or provenance.get("bootstrap_unit", "record") != "record"):
        raise ValueError("Expected the epoch-30 diagnostic report with the original record bootstrap")
    rows = []
    for row in report["rows"]:
        if row["method"] != "linear" or row["candidate"] != "A0prime_v2_own":
            continue
        if row["seeds"] != [0, 1, 2]:
            raise ValueError(f"Missing historical probe seeds for {row['task']} at {row['pct']}%")
        primary = row["primary"]
        boot = primary["bootstrap"]
        low, high = boot["interval"]
        rows.append(dict(task=row["task"], train_percent=row["pct"], a0_mean=primary["base_mean"],
                         a0_sd=primary["base_sd"], v2_own_mean=primary["candidate_mean"],
                         v2_own_sd=primary["candidate_sd"], ensemble_delta=primary["ensemble_delta"],
                         paired_delta_ci_lower=low, paired_delta_ci_upper=high, test_records=row["test_records"],
                         evaluated_labels=primary["classes"], resamples=boot["replicates"],
                         defined_resamples=boot["defined"]))
    return rows


def published_probe_rows(rows):
    indexed = {}
    for row in rows:
        key = (int(row["train_percent"]), row["task"])
        if key in indexed or int(row["resamples"]) != 2000 or not 0 < int(row["defined_resamples"]) <= 2000:
            raise ValueError(f"Duplicate or invalid diagnostic cell {key}")
        indexed[key] = {name: row[name] for name in PROBE_FIELDS}
    if set(indexed) != {(pct, task) for pct in (100, 10, 1) for task in TASKS}:
        raise ValueError("Expected all six tasks at 100%, 10% and 1% in the diagnostic source")
    return [indexed[pct, task] for pct in (100, 1) for task in CSV_TASK_ORDER]


def clinical_rows(auc_text, contrasts_text):
    models = {}
    for row in csv.DictReader(io.StringIO(auc_text)):
        if (row["family"], row["metric"]) != ("ALL", "semantic_alignment"):
            continue
        if row["model"] in models or int(row["cells"]) != 75:
            raise ValueError(f"Duplicate or incomplete clinical result for {row['model']}")
        models[row["model"]] = {key: row[key] for key in CLINICAL_FIELDS}
    if set(models) != set(MODELS):
        raise ValueError("Expected four clinical models with 75 cells each")
    contrasts = [row for row in csv.DictReader(io.StringIO(contrasts_text))
                 if (row["family"], row["metric"], row["layer"], row["comparison"]) ==
                 ("ALL", "semantic_alignment", "ALL", "trained_v2_minus_random_v2")]
    if len(contrasts) != 1:
        raise ValueError("Expected one paired pretrained-versus-random v2 clinical comparison")
    contrast = contrasts[0]
    delta = float(models["heartlang_v2own"]["auc"]) - float(models["heartlang_random_v2own"]["auc"])
    if not math.isclose(delta, float(contrast["difference"]), abs_tol=1e-12):
        raise ValueError("The paired clinical contrast disagrees with the model AUCs")
    if not -1 <= float(contrast["ci_low"]) <= float(contrast["ci_high"]) <= 1:
        raise ValueError("Invalid paired clinical confidence interval")
    return [models[name] for name in MODELS], contrast


def csv_bytes(fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def marked_section(document, name, content):
    begin = f"<!-- BEGIN generated: {name} -->"
    end = f"<!-- END generated: {name} -->"
    if document.count(begin) != 1 or document.count(end) != 1:
        raise ValueError(f"Missing or duplicated README markers for {name}")
    before, body = document.split(begin)
    _, after = body.split(end)
    return f"{before}{begin}\n\n{content}\n\n{end}{after}"


def replace_file(path, data):
    with TemporaryDirectory(dir=path.parent) as scratch:
        temporary = Path(scratch) / path.name
        temporary.write_bytes(data)
        if path.is_file():
            temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)


def comparison_section(rows):
    scores = {(row["task"], int(row["percent"])): [float(row[f"{arm}_primary_macro_auroc"]) for arm in ARMS]
              for row in rows}
    if set(scores) != {(task, pct) for task in TASKS for pct in (100, 10, 1)}:
        raise ValueError("Expected six tasks at 100%, 10% and 1% in the four-model comparison")
    wins = {pct: sum(max(scores[t, pct]) == scores[t, pct][-1] for t in TASKS) for pct in (100, 10, 1)}
    lines = ["Test macro-AUROC with all training labels, classifier seed 0:", "",
             "| Task | Original + VQ | Improved + VQ | Original + 8 axes | Improved + 8 axes |", "|---|---:|---:|---:|---:|"]
    for task, label in TASKS.items():
        cells = [f"{value:.3f}" for value in scores[task, 100]]
        best = scores[task, 100].index(max(scores[task, 100]))
        cells[best] = f"**{cells[best]}**"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", f"Improved segmentation with eight axes ranks first in {wins[100]}/6 tasks with 100% of the labels, "
              f"{wins[10]}/6 with 10% and {wins[1]}/6 with 1%. "
              "[All 18 conditions](docs/results/paper8_comparison.csv)"]
    return "\n".join(lines)


def update_readme(document, detection, probes, clinical, contrast, comparison):
    measurements = {(r["metric"], r["variant"]): float(r["value"]) for r in detection}

    def change(metric, unit):
        return f"{measurements[metric, 'A0']:.2f} to {measurements[metric, 'v2']:.2f}{unit}"

    detection_text = (f"On 20,000 MIMIC-IV-ECG records, heart-rate error fell from {change('heart_rate_mae_bpm', ' bpm')}, "
                      f"and records read at about twice the true rate from {change('double_heart_rate_percent', '%')}. "
                      f"On CSN, records exceeding the 256-token limit fell from {change('truncated_records_percent', '%')}.")
    document = marked_section(document, "detection", detection_text)
    document = marked_section(document, "comparison", comparison_section(comparison))

    table = ["| Task | 100% labels, original | 100% labels, improved | 1% labels, original | 1% labels, improved |",
             "|---|---:|---:|---:|---:|"]
    scores = {(r["task"], int(r["train_percent"])): r for r in probes}
    for task, label in TASKS.items():
        values = [float(scores[task, pct][key]) for pct in (100, 1) for key in ("a0_mean", "v2_own_mean")]
        table.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    higher = {pct: sum(float(scores[t, pct]["v2_own_mean"]) > float(scores[t, pct]["a0_mean"])
                       for t in TASKS) for pct in (100, 1)}
    positive = sum(float(scores[t, 100]["paired_delta_ci_lower"]) > 0 for t in TASKS)
    table.extend(["", f"With 100% of the labels, improved segmentation scores higher on {higher[100]}/{len(TASKS)} tasks, "
                  f"and the 95% interval of the difference lies above 0 on {positive}/{len(TASKS)}. "
                  f"With 1%, it scores higher on {higher[1]}/{len(TASKS)}. "
                  "[Differences and intervals](docs/results/diagnostic_performance.csv)"])
    document = marked_section(document, "diagnostic", "\n".join(table))

    auc = {r["model"]: float(r["auc"]) for r in clinical}
    low, high = float(contrast["ci_low"]), float(contrast["ci_high"])
    clinical_text = (f"With random weights, the score is {auc['heartlang_random_a0']:.3f} for the original segmentation and "
                     f"{auc['heartlang_random_v2own']:.3f} for the improved one. Pretraining the improved model gives "
                     f"{auc['heartlang_v2own']:.3f} (difference from random weights: 95% CI [{low:.4f}, {high:.4f}]).")
    if low <= 0 <= high:
        clinical_text += " For the improved model, we could not detect a change from pretraining."
    return marked_section(document, "clinical", clinical_text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify the tracked README and CSVs (default)")
    mode.add_argument("--write", action="store_true", help="update changed README sections and CSVs")
    parser.add_argument("--phase1b-root", type=Path, help="directory with mimic/summary.json and csn/summary.json")
    parser.add_argument("--diagnostic-json", type=Path, help="full_ep30 aggregate from the three-seed probes")
    parser.add_argument("--clinical-summary", type=Path, help="directory with model_auc.csv and model_contrasts.csv")
    args = parser.parse_args()
    provenance = json.loads((ROOT / RESULTS / "provenance.json").read_text(encoding="utf-8"))
    manifest = provenance["sources"]
    if args.phase1b_root:
        detection = detection_rows(args.phase1b_root)
    else:
        detection = list(csv.DictReader(io.StringIO((ROOT / RESULTS / "detection_summary.csv").read_text(encoding="utf-8"))))
    if args.diagnostic_json:
        probes = published_probe_rows(diagnostic_json_rows(args.diagnostic_json))
    else:
        table = archived_source(PROBE_TABLE, manifest)
        probes = published_probe_rows(r for r in csv.DictReader(io.StringIO(table)) if r["label_policy"] == "primary")
    if args.clinical_summary:
        clinical, contrast = clinical_rows((args.clinical_summary / "model_auc.csv").read_text(encoding="utf-8"),
                                          (args.clinical_summary / "model_contrasts.csv").read_text(encoding="utf-8"))
    else:
        clinical, contrast = clinical_rows(archived_source(CLINICAL + "model_auc.csv", manifest),
                                          archived_source(CLINICAL + "model_contrasts.csv", manifest))

    comparison_bytes = (ROOT / RESULTS / "paper8_comparison.csv").read_bytes()
    if hashlib.sha256(comparison_bytes).hexdigest() != provenance["eight_axis_results"]["sha256"]:
        raise ValueError("Four-model comparison differs from its recorded SHA-256")
    comparison = list(csv.DictReader(io.StringIO(comparison_bytes.decode("utf-8"))))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    outputs = {
        RESULTS / "detection_summary.csv": csv_bytes(DETECTION_FIELDS, detection),
        RESULTS / "diagnostic_performance.csv": csv_bytes(PROBE_FIELDS, probes),
        RESULTS / "clinical_accessibility.csv": csv_bytes(CLINICAL_FIELDS, clinical),
        Path("README.md"): update_readme(readme, detection, probes, clinical, contrast, comparison).encode("utf-8"),
    }
    changed = [name for name, data in outputs.items()
               if not (ROOT / name).is_file() or (ROOT / name).read_bytes() != data]
    if changed and not args.write:
        raise ValueError("Published results differ: " + ", ".join(map(str, changed)))
    for name in changed:
        replace_file(ROOT / name, outputs[name])
    for name, local in (("Detection", args.phase1b_root), ("Diagnostic", args.diagnostic_json),
                        ("Clinical", args.clinical_summary)):
        print(f"{name}: {local if local else 'published aggregate'}")
    print(f"Verified 4 README sections and 4 result CSVs. Files updated: {len(changed)}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
