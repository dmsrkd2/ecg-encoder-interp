"""Run independent dense controls and the amended all-cell SAE grid."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from adapter import suffix
from common import DEFAULT_ROOT, PROJECT, identity, sha256, write_json
from grid import read_csv, reconstruction_guard, resources, run_cell
from policy import active_manifest, amendment


def child(root, label, script, arguments):
    with (root / "amendment1" / f"{label}.log").open("ab", buffering=0) as stream:
        subprocess.run([sys.executable, str(Path(__file__).resolve().parent / script), *arguments, "--root", str(root)],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def main(root):
    entry = amendment(root)
    if not entry or entry["cells"] != 300:
        raise RuntimeError("The authorized 300-cell amendment is required")
    registration = root / "preregistration.json"
    output = root / "amendment1"
    manifest = active_manifest(root)
    rows = read_csv(manifest)
    config = output / "run/config.json"
    if config.exists():
        raise FileExistsError(config)
    completed = [row for row in rows if Path(row["metrics"]).exists()]
    for row in completed:
        receipt = json.loads((Path(row["checkpoint"]).parent / "complete.json").read_text())
        if sha256(row["checkpoint"]) != receipt["checkpoint_sha256"] or sha256(row["metrics"]) != receipt["metrics_sha256"]:
            raise ValueError("A reused completed SAE artifact has changed")
    write_json(config, {**identity(), "wrapper_sha256": sha256(__file__), "reused_cells": len(completed),
               "input_sha256": {str(path): sha256(path) for path in (registration, manifest)},
               "execution": "GPU0 begins remaining SAE immediately; GPU1 begins independent dense and init1/2 extraction immediately, then joins the SAE queue. All-cell audit, stability, bootstrap and common-scale AUC follow."})
    old_report = PROJECT / "HeartLang/reports/interpbench_a0_vs_v2.md"
    snapshot = output / "report_before_resume.md"
    if not snapshot.exists():
        snapshot.write_bytes(old_report.read_bytes())
    write_json(root / "progress.json", {"stage": "amendment1_resuming", "status": "running", "planned_cells": 300, "updated_unix": time.time()})
    child(root, "resume_report", "report.py", [])
    tasks = queue.Queue()
    pending = [row for row in rows if not Path(row["metrics"]).exists()]
    pending.sort(key=lambda row: (int(row["expansion_E"]), int(row["layer"]), int(row["seed"]), row["model"]))
    for row in pending:
        tasks.put(row)
    stop = threading.Event()
    lock = threading.Lock()
    guard = reconstruction_guard(root, rows)
    if not guard["passed"]:
        stop.set()
    write_json(root / "progress.json", {"stage": "amendment1_sae_and_dense", "status": "running", "planned_cells": 300, "updated_unix": time.time()})

    def sae(gpu):
        while not stop.is_set():
            try:
                row = tasks.get_nowait()
            except queue.Empty:
                return
            try:
                run_cell(root, row, gpu)
                with lock:
                    current = reconstruction_guard(root, rows)
                    write_json(output / "sae_progress.json", {**current, "updated_unix": time.time()})
                    if not current["passed"]:
                        stop.set()
            except BaseException:
                stop.set()
                raise
            finally:
                tasks.task_done()

    def dense():
        gpu = 1
        try:
            for seed in (None, 0, 1, 2):
                for arm in ("A0", "v2_own"):
                    name = suffix(arm, seed)
                    complete = root / "results/probe_features" / name / "complete.json"
                    if not complete.exists():
                        resources(root, gpu)
                        child(root, f"extract_{name}", "adapter.py", ["extract", "--arm", arm, "--random-seed", str(seed), "--device", "cuda:1"])
                    for layer in (0, 3, 6, 8, 11):
                        destination = root / "dense" / name / f"layer_{layer:02d}/complete.json"
                        if not destination.exists():
                            resources(root, gpu)
                            child(root, f"dense_{name}_L{layer}", "dense.py", ["--model", name, "--layer", str(layer), "--device", "cuda:1"])
                        write_json(output / "dense_progress.json", {"model": name, "layer": layer, "completed_cells": len(list((root / "dense").glob("*/layer_*/complete.json"))), "planned_cells": 40, "updated_unix": time.time()})
                        print(f"독립 dense 완료: {name}/층{layer}", flush=True)
            child(root, "dense_report", "report.py", [])
            sae(gpu)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(sae, 0), executor.submit(dense)]
        for future in futures:
            future.result()
    if stop.is_set():
        write_json(root / "progress.json", {"stage": "amendment1_reconstruction_guard", "status": "stopped", "updated_unix": time.time()})
        child(root, "reconstruction_stop_report", "report.py", [])
        return
    for stage, script, arguments in (("audit_stability", "postprocess.py", ["audit"]), ("patient_bootstrap", "postprocess.py", ["bootstrap"]),
                                     ("all_cell_auc", "summarize_all.py", []), ("final_report", "report.py", [])):
        write_json(root / "progress.json", {"stage": "amendment1_"+stage, "status": "running", "updated_unix": time.time()})
        child(root, stage, script, arguments)
    write_json(output / "run/complete.json", {**identity(), "config_sha256": sha256(config), "sae_cells": 300, "dense_cells": 40})
    write_json(root / "progress.json", {"stage": "amendment1_complete", "status": "complete", "updated_unix": time.time()})
    print("300셀 전체·독립 dense·공식 시드 재현성·전 셀 환자 bootstrap·다섯 폭 AUC 보고서 완료", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    try:
        main(args.root.resolve())
    except BaseException as error:
        write_json(args.root.resolve() / "amendment1/failure.json", {**identity(), "error_type": type(error).__name__, "error": str(error), "updated_unix": time.time()})
        write_json(args.root.resolve() / "progress.json", {"stage": "amendment1_error", "status": "stopped", "updated_unix": time.time()})
        raise
