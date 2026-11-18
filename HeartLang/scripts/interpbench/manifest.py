"""Build and validate the unmodified official patient and concept manifests."""
import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from common import DEFAULT_ROOT, PROJECT, identity, sha256, write_json


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def record_hash(rows):
    return hashlib.sha256("\n".join(f"{row['ecg_id']}\t{row['split']}" for row in rows).encode()).hexdigest()


def run(root):
    official = root / "interpbench"
    log_path = root / "unit_tests_numpy23.log"
    log = log_path.read_text()
    if "\nOK (skipped=4)" not in log or "FAILED (" in log:
        raise RuntimeError("The approved compatibility retry must pass before manifest construction")
    if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=official).returncode:
        raise RuntimeError("Official source changed")
    official_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=official, text=True).strip()
    retry = root / "preparation/attempt_numpy23/config.json"
    if retry.exists():
        raise FileExistsError(retry)
    write_json(retry, {**identity(), "source_sha256": sha256(__file__), "official_commit": official_sha,
                       "official_source_unchanged": True, "numpy": version("numpy"),
                       "tests": 34, "passed": 30, "skipped": 4, "errors": 0,
                       "approval": "User explicitly approved pinning NumPy 2.3.x in this separate environment and rerunning the same tests.",
                       "inputs": {str(path): sha256(path) for path in
                                  (log_path, root / "unit_tests.log", official / "pyproject.toml")}})
    native = (PROJECT / "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3").resolve()
    plus = (PROJECT / "data/ptb-xl-plus-1.0.1").resolve()
    view = root / "data_layout/ptb-xl"
    view.mkdir(parents=True, exist_ok=True)
    link = view / "1.0.3"
    if link.exists():
        if link.resolve() != native:
            raise ValueError("Preserving a different data layout")
    else:
        link.symlink_to(native, target_is_directory=True)
    os.environ["PTBXL_ROOT"] = str(view)
    os.environ["PTBXL_PLUS_ROOT"] = str(plus)
    sys.path.insert(0, str(official))
    from benchmark_v1.config import FEATURE_FILES, LABEL_FILES, expand_source_columns, load_concepts
    from benchmark_v1.build_manifest import build_manifest

    concepts = [item for item in load_concepts() if item.main.lower() == "yes"]
    columns = {}
    for name in {item.source_file for item in concepts}:
        with FEATURE_FILES[name].open(newline="") as stream:
            columns[name] = set(next(csv.reader(stream)))
    missing = [{"concept": item.concept_id, "source_file": item.source_file, "column": column}
               for item in concepts for column in expand_source_columns(item.source_columns)
               if column not in columns[item.source_file]]
    if len(concepts) != 49 or missing:
        write_json(root / "preparation/manifest_stop.json", {
            **identity(), "concepts": len(concepts), "missing_source_columns": missing,
            "reason": "Explicit concept-source stop condition"})
        raise RuntimeError(f"공식 개념 원천 검증 실패: 개념 {len(concepts)}개, 누락 열 {len(missing)}개")
    sources = {**{f"feature:{key}": value for key, value in FEATURE_FILES.items()},
               **{f"label:{key}": value for key, value in LABEL_FILES.items()}}
    inputs = {str(path): sha256(path) for path in sources.values() if path.exists()}
    inputs[str(official / "configs/concepts.csv")] = sha256(official / "configs/concepts.csv")
    inputs[str(log_path)] = sha256(log_path)
    config = root / "preparation/manifest/config.json"
    if config.exists():
        raise FileExistsError(config)
    write_json(config, {**identity(), "source_sha256": sha256(__file__), "official_commit": official_sha,
                        "PTBXL_ROOT": str(view), "PTBXL_PLUS_ROOT": str(plus), "native_ptbxl_root": str(native),
                        "layout_note": "Official metadata code expects PTBXL_ROOT/1.0.3; a read-only symlink view preserves the server dataset.",
                        "inputs": inputs, "concept_count": len(concepts), "missing_source_columns": missing,
                        "entrypoint": "benchmark_v1.build_manifest.build_manifest"})
    paths = build_manifest(root / "results/manifest")
    rows = read(paths.split)
    concept_rows = read(paths.concepts_matrix)
    if len(rows) != 21799 or len(concept_rows) != 21799:
        write_json(root / "preparation/manifest/stop.json", {"split_rows": len(rows), "concept_rows": len(concept_rows)})
        raise RuntimeError("공식 manifest 행 수가 21,799가 아닙니다.")
    if len(concept_rows[0])-1 != 49 or not all(row["patient_level"] == "true" for row in rows):
        raise RuntimeError("공식 49개 개념 또는 환자 단위 분할 검증에 실패했습니다.")
    patients = {name: {row["patient_id"] for row in rows if row["split"] == name} for name in ("train", "val", "test")}
    if any(patients[a] & patients[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("공식 분할 사이에 같은 환자가 있습니다.")
    write_json(root / "preparation/manifest/complete.json", {
        **identity(), "config_sha256": sha256(config), "rows": len(rows), "concepts": 49,
        "split_counts": dict(Counter(row["split"] for row in rows)),
        "patient_counts": {key: len(value) for key, value in patients.items()}, "cross_split_patients": 0,
        "ordered_ecg_id_split_sha256": record_hash(rows),
        "outputs": {str(path): sha256(path) for path in (paths.split, paths.concepts_matrix, paths.tasks_matrix)},
    })
    print(f"공식 manifest 검증 통과: {len(rows):,}행, 49개 개념, 분할 {dict(Counter(row['split'] for row in rows))}, 환자 중복 0", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    run(parser.parse_args().root.resolve())
