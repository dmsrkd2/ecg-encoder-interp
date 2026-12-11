"""Reproduce the three historical README results from archived or local experiment summaries."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from readme_detection import FIELDS as DETECTION_FIELDS, detection_report_rows, detection_rows


ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("docs/results")
PHASE1_REPORT = "HeartLang/reports/a0prime_phase1b.md"
PROBE_TABLE = "reports/artifacts/heartlang-a0prime-v2/linear_probe_comparison.csv"
CLINICAL = "HeartLang/reports/interpbench/"
TASKS = {
    "ptb_super": "PTB-XL · 진단 대분류", "ptb_sub": "PTB-XL · 진단 세부 분류",
    "ptb_form": "PTB-XL · 파형 모양", "ptb_rhythm": "PTB-XL · 리듬",
    "cpsc2018": "CPSC2018", "csn": "CSN",
}
CSV_TASK_ORDER = ("cpsc2018", "csn", "ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm")
PROBE_FIELDS = ("task", "train_percent", "a0_mean", "a0_sd", "v2_own_mean", "v2_own_sd",
                "ensemble_delta", "paired_delta_ci_lower", "paired_delta_ci_upper", "test_records",
                "evaluated_labels", "resamples", "defined_resamples")
MODELS = ("heartlang_a0", "heartlang_v2own", "heartlang_random_a0", "heartlang_random_v2own")
CLINICAL_FIELDS = ("model", "auc", "ci_low", "ci_high", "cells")


def archived_source(name, manifest):
    record = manifest[name]
    commit = record["commit"]
    result = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=ROOT, capture_output=True)
    if result.returncode:
        raise ValueError(f"Cannot read {commit}:{name}. Fetch the archive with "
                         f"git fetch --depth=1 --filter=blob:none origin {commit}")
    if hashlib.sha256(result.stdout).hexdigest() != record["sha256"]:
        raise ValueError(f"Archived source SHA-256 differs for {name}")
    return result.stdout.decode("utf-8")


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


def update_readme(document, detection, probes, clinical, contrast):
    measurements = {(r["metric"], r["variant"]): float(r["value"]) for r in detection}

    def change(metric):
        return f"{measurements[metric, 'A0']:.2f} → {measurements[metric, 'v2']:.2f}"

    detection_text = (f"MIMIC-IV-ECG 2만 기록 코호트에서 심박수 오차는 **{change('heart_rate_mae_bpm')} bpm**, "
                      f"심박수를 약 두 배로 검출한 비율은 **{change('double_heart_rate_percent')}%**였습니다. "
                      f"CSN에서 256토큰을 초과한 기록은 **{change('truncated_records_percent')}%**였습니다.")
    document = marked_section(document, "detection", detection_text)

    table = ["| 평가 과제 | 라벨 100% · 기존 A0 | 라벨 100% · 개선 v2 | 라벨 1% · 기존 A0 | 라벨 1% · 개선 v2 |",
             "|---|---:|---:|---:|---:|"]
    scores = {(r["task"], int(r["train_percent"])): r for r in probes}
    for task, label in TASKS.items():
        values = [float(scores[task, pct][key]) for pct in (100, 1) for key in ("a0_mean", "v2_own_mean")]
        table.append(f"| {label} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    higher = {pct: sum(float(scores[t, pct]["v2_own_mean"]) > float(scores[t, pct]["a0_mean"])
                       for t in TASKS) for pct in (100, 1)}
    positive = sum(float(scores[t, 100]["paired_delta_ci_lower"]) > 0 for t in TASKS)
    table.extend(["", f"라벨 100%에서 v2의 평균 AUROC가 더 높은 과제는 {higher[100]}/{len(TASKS)}개였고, "
                  f"차이의 95% 신뢰구간 하한이 0보다 큰 과제는 {positive}/{len(TASKS)}개였습니다. "
                  f"라벨 1%에서는 {higher[1]}/{len(TASKS)}개 과제에서 평균 AUROC가 더 높았습니다. "
                  "[평가 방법](docs/methods.md) · [과제별 차이와 95% 신뢰구간](docs/results/diagnostic_performance.csv)"])
    document = marked_section(document, "diagnostic", "\n".join(table))

    auc = {r["model"]: float(r["auc"]) for r in clinical}
    low, high = float(contrast["ci_low"]), float(contrast["ci_high"])
    clinical_text = (f"무작위 가중치에서 측정한 상관 AUC는 A0 **{auc['heartlang_random_a0']:.3f}**, "
                     f"v2 **{auc['heartlang_random_v2own']:.3f}**였습니다. 사전학습한 v2의 상관 AUC는 "
                     f"**{auc['heartlang_v2own']:.3f}**입니다. 사전학습 후 값에서 무작위 가중치의 값을 뺀 차이의 95% 신뢰구간은 "
                     f"**[{low:.4f}, {high:.4f}]**였습니다.")
    if low <= 0 <= high:
        clinical_text += " 이 구간은 0을 포함해 사전학습 전후의 차이를 확인하기 어려웠습니다."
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
    manifest = json.loads((ROOT / RESULTS / "provenance.json").read_text(encoding="utf-8"))["sources"]
    if args.phase1b_root:
        detection = detection_rows(args.phase1b_root)
    else:
        detection = detection_report_rows(archived_source(PHASE1_REPORT, manifest))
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

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    outputs = {
        RESULTS / "detection_summary.csv": csv_bytes(DETECTION_FIELDS, detection),
        RESULTS / "diagnostic_performance.csv": csv_bytes(PROBE_FIELDS, probes),
        RESULTS / "clinical_accessibility.csv": csv_bytes(CLINICAL_FIELDS, clinical),
        Path("README.md"): update_readme(readme, detection, probes, clinical, contrast).encode("utf-8"),
    }
    changed = [name for name, data in outputs.items()
               if not (ROOT / name).is_file() or (ROOT / name).read_bytes() != data]
    if changed and not args.write:
        raise ValueError("Published results differ: " + ", ".join(map(str, changed)))
    for name in changed:
        replace_file(ROOT / name, outputs[name])
    for name, local in (("Detection", args.phase1b_root), ("Diagnostic", args.diagnostic_json),
                        ("Clinical", args.clinical_summary)):
        print(f"{name}: {local if local else 'pinned Git archive'}")
    print(f"Verified 3 historical README sections and 3 result CSVs. Files updated: {len(changed)}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
