"""Schedule unchanged official SAE cells and enforce the preregistered gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import DEFAULT_ROOT, identity, sha256, write_json
from policy import active_manifest, revised


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def manifest(root):
    if revised(root):
        return read_csv(active_manifest(root))
    sys.path.insert(0, str(root / "interpbench"))
    from benchmark_v1.multiscale_sae import build_manifest_rows_from_specs, discover_layer_specs
    models = {name: name for name in ("heartlang_a0", "heartlang_v2own", "heartlang_random_a0", "heartlang_random_v2own")}
    from adapter import ordered_hash
    expected = json.loads((root / "preparation/manifest/complete.json").read_text())["ordered_ecg_id_split_sha256"]
    for name in models:
        feature_root = root / "results/probe_features" / name
        complete = json.loads((feature_root / "complete.json").read_text())
        actual = ordered_hash(read_csv(feature_root / "records.csv"))
        if actual != expected:
            raise RuntimeError(f"Feature row ordering differs from the official manifest: {name}")
        for relative, digest in complete["files"].items():
            if sha256(feature_root / relative) != digest:
                raise ValueError(f"Feature hash differs: {name}/{relative}")
        alignment = feature_root / "alignment.json"
        if not alignment.exists():
            write_json(alignment, {**identity(), "canonical_ordered_ecg_id_split_sha256": actual,
                       "manifest_sha256": sha256(root / "results/manifest/split.csv"),
                       "records_sha256": sha256(feature_root / "records.csv"),
                       "note": "Canonical encoding is tab-separated rows joined by newline without a trailing newline; early adapter receipts used comma-separated rows with a trailing newline. Their immutable receipts are preserved."})
    specs = discover_layer_specs(root, model_suffixes=models)
    for name in models:
        layers = [spec.layer for spec in specs if spec.model == name]
        if layers != [0, 3, 6, 8, 11]:
            raise RuntimeError(f"Official depth mapping differs: {name}: {layers}")
        print(f"공식 깊이 매핑 {name}: {layers}", flush=True)
    output = root / "results/multiscale_sae"
    destination = output / "training_manifest.csv"
    if destination.exists():
        return read_csv(destination)
    trained = [spec for spec in specs if "random" not in spec.model]
    random = [spec for spec in specs if "random" in spec.model]
    rows = build_manifest_rows_from_specs(trained, output)
    rows += build_manifest_rows_from_specs(random, output, expansions=(8,))
    for index, row in enumerate(rows):
        row["task_index"] = index
    if len(rows) != 180:
        raise RuntimeError(f"Expected 180 SAE cells, got {len(rows)}")
    inputs = [root / "preregistration.json", root / "results/manifest/concepts_matrix.csv", root / "results/manifest/split.csv"]
    for name in models:
        inputs.append(root / "results/probe_features" / name / "complete.json")
    write_json(output / "config.json", {**identity(), "official_sha": "de4e19d9ee8786eadef9d6530a01d585f933e8fc",
                 "entrypoints": ["discover_layer_specs", "build_manifest_rows_from_specs"], "cells": len(rows),
                 "input_sha256": {str(path): sha256(path) for path in inputs},
                 "manifest_layers": [0, 3, 6, 8, 11], "checkpoint_every": 100})
    write_csv(destination, rows)
    return read_csv(destination)


def resources(root, gpu):
    from adapter import reserve
    reserve(root, 2*1024**3)
    memory = subprocess.check_output(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    if int(memory.strip()) > 1024:
        raise RuntimeError(f"GPU {gpu} is occupied before cell launch")


def run_cell(root, row, gpu):
    destination = Path(row["metrics"])
    if destination.exists():
        payload = json.loads(destination.read_text())
        if payload.get("status") == "complete" and payload.get("config_hash") == row["config_hash"]:
            return 0.
        raise RuntimeError(f"Existing metrics do not match the manifest: {destination}")
    resources(root, gpu)
    cell = Path(row["checkpoint"]).parent
    inputs = [Path(row["activation_path"]), Path(row["records_path"]), root / "preregistration.json", root / "results/manifest/concepts_matrix.csv",
              root / "interpbench/scripts/run_multiscale_sae_task.py", root / "interpbench/benchmark_v1/sae_reconciliation/batchtopk_sae.py"]
    config_path = cell / "config.json"
    if not config_path.exists():
        write_json(config_path, {**identity(), "manifest_row": row, "device": f"cuda:{gpu}",
                     "input_sha256": {str(path): sha256(path) for path in inputs}, "wrapper_sha256": sha256(__file__)})
    command = [sys.executable, str(root / "interpbench/scripts/run_multiscale_sae_task.py"),
               "--manifest", str(active_manifest(root)), "--task-index", row["task_index"],
               "--device", f"cuda:{gpu}", "--concepts", str(root / "results/manifest/concepts_matrix.csv"), "--checkpoint-every", "100"]
    started = time.monotonic()
    print(f"공식 SAE 시작: GPU {gpu}, {row['model']}, 층 {row['layer']}, E={row['expansion_E']}, seed={row['seed']}", flush=True)
    with (cell / "official_train.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            if time.monotonic()-started > 6*3600:
                process.terminate()
                process.wait(timeout=120)
                raise RuntimeError("Single GPU cell exceeded the six-hour resource limit")
            time.sleep(5)
    if process.returncode:
        raise RuntimeError(f"Official SAE task failed: {row['task_index']}, exit={process.returncode}; see {cell/'official_train.log'}")
    elapsed = time.monotonic()-started
    payload = json.loads(destination.read_text())
    val = payload["validation"]
    write_json(cell / "complete.json", {**identity(), "seconds": elapsed, "config_sha256": sha256(config_path),
                 "checkpoint_sha256": sha256(row["checkpoint"]), "metrics_sha256": sha256(destination)})
    print(f"공식 SAE 완료: {row['model']}/층{row['layer']}/E{row['expansion_E']}/seed{row['seed']}, {elapsed:.1f}초, val R²={val['recon_R2']:.5f}, dead={val['dead_fraction']:.5f}", flush=True)
    return elapsed


def run_stage(root, rows):
    def worker(gpu):
        elapsed = []
        for row in rows[gpu::2]:
            elapsed.append(run_cell(root, row, gpu))
        return elapsed
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker, gpu) for gpu in range(2)]
        return [value for future in futures for value in future.result()]


def e8_gate(root, rows):
    first = [row for row in rows if "random" not in row["model"] and int(row["expansion_E"]) == 8]
    summaries = []
    for row in first:
        payload = json.loads(Path(row["metrics"]).read_text())
        val = payload["validation"]
        passed = val["recon_R2"] >= .90 and val["dead_fraction"] < .20
        summaries.append({"task_index": int(row["task_index"]), "model": row["model"], "layer": int(row["layer"]), "seed": int(row["seed"]),
                          "validation_recon_R2": val["recon_R2"], "validation_dead_fraction": val["dead_fraction"], "validation_mean_l0": val["mean_l0"], "passed": passed})
    failed = sum(not row["passed"] for row in summaries)
    output = root / "results/multiscale_sae"
    write_csv(output / "e8_fidelity.csv", summaries)
    result = {**identity(), "cells": len(summaries), "passed_cells": len(summaries)-failed, "failed_cells": failed,
              "passed": failed < 15, "rule": "At least 15 of 30 trained E8 cells failing validation R2>=0.90 and dead<0.20 stops the remaining analyses.",
              "input_sha256": {str(Path(row["metrics"])): sha256(row["metrics"]) for row in first}}
    write_json(output / "e8_gate.json", result)
    return result


def main(root, stage):
    rows = manifest(root)
    if revised(root):
        selected = [row for row in rows if (int(row["expansion_E"]) == 8 and "random" not in row["model"])] if stage == "e8" else rows
        if not reconstruction_guard(root, rows)["passed"]:
            return False
        run_stage(root, selected)
        return reconstruction_guard(root, rows)["passed"]
    first = [row for row in rows if "random" not in row["model"] and int(row["expansion_E"]) == 8]
    if stage == "e8":
        elapsed = run_stage(root, first)
        gate = e8_gate(root, rows)
        write_json(root / "results/multiscale_sae/e8_runtime.json", {"cell_seconds": elapsed, "median_cell_seconds": __import__("statistics").median(elapsed),
                   "remaining_cells": 150, "note": "Wider dictionaries cost more; E8 median alone is a lower-resolution planning estimate, not an exact wider-grid forecast."})
        print(f"E=8 멈춤 판정: {gate['passed_cells']}/30 통과, 계속 진행={gate['passed']}", flush=True)
        return gate["passed"]
    gate = json.loads((root / "results/multiscale_sae/e8_gate.json").read_text())
    if not gate["passed"]:
        raise RuntimeError("The preregistered E8 stop gate prevents further work")
    rest = [row for row in rows if row not in first]
    run_stage(root, rest)
    return True


def reconstruction_guard(root, rows):
    completed = []
    for row in rows:
        path = Path(row["metrics"])
        if path.exists():
            payload = json.loads(path.read_text())
            if payload.get("status") == "complete":
                completed.append(payload)
    poor = sum(item["validation"]["recon_R2"] < .90 for item in completed)
    original = [item for item in completed if int(item["expansion_E"]) == 8 and "random" not in item["model"]]
    initial_poor = sum(item["validation"]["recon_R2"] < .90 for item in original)
    passed = not ((len(original) == 30 and initial_poor > 15) or poor > len(rows)/2)
    result = {**identity(), "passed": passed, "completed_cells": len(completed), "planned_cells": len(rows),
              "reconstruction_below_090": poor, "original_E8_below_090": initial_poor,
              "rule": "R2 below 0.90 in a strict majority only; dead fraction never excludes cells or stops execution."}
    write_json(root / "amendment1/reconstruction_guard.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("e8", "remaining"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    raise SystemExit(0 if main(args.root.resolve(), args.stage) else 2)
