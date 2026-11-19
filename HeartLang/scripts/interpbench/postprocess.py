"""Call official audits, decoder matching, and patient bootstrap unchanged."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from common import DEFAULT_ROOT, identity, sha256, write_json
from grid import read_csv, write_csv
from policy import active_manifest


def official_call(root, script, arguments, log):
    command = [sys.executable, str(root / "interpbench/scripts" / script), *map(str, arguments)]
    with log.open("ab", buffering=0) as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def audits(root):
    all_rows = read_csv(active_manifest(root))
    for kind in ("trained", "random"):
        rows = [row for row in all_rows if ("random" in row["model"]) == (kind == "random")]
        output = root / "results" / f"audit_{kind}"
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "training_manifest.csv", rows)
        write_json(output / "protocol.json", {"models": list(dict.fromkeys(row["model"] for row in rows)),
                     "relative_depths": [0., .25, .5, .75, 1.], "expansion_E": sorted({int(row["expansion_E"]) for row in rows}),
                     "seeds": [4311, 4312, 4313]})
        if not (output / "config.json").exists():
            write_json(output / "config.json", {**identity(), "wrapper_sha256": sha256(__file__),
                       "input_sha256": {str(path): sha256(path) for path in (output / "training_manifest.csv", output / "protocol.json", root / "preregistration.json")},
                       "reason": "Separate complete factorial views for trained and random backbones. Expansion support comes from the active manifest; no fidelity exclusion. Original task indices and file paths retained."})
        official_call(root, "audit_multiscale_sae.py", ["--root", output], output / "official_audit.log")
        official_call(root, "analyze_multiscale_sae_stability.py", ["--root", output], output / "official_stability.log")
        print(f"공식 완전성 감사·시드 재현성 완료: {kind}", flush=True)


def bootstrap(root):
    manifest = active_manifest(root)
    rows = read_csv(manifest)
    output = root / "results/multiscale_sae/patient_bootstrap"
    def worker(gpu):
        for row in rows[gpu::2]:
            cell = output / f"task_{int(row['task_index']):06d}"
            cell.mkdir(parents=True, exist_ok=True)
            summary = cell / "test_patient_bootstrap.json"
            if summary.exists() and json.loads(summary.read_text()).get("status") == "complete":
                continue
            from grid import resources
            resources(root, gpu)
            paths = [manifest, Path(row["checkpoint"]), Path(row["metrics"]), Path(row["concept_metrics"]),
                     root / "results/manifest/split.csv", root / "results/manifest/concepts_matrix.csv", root / "preregistration.json"]
            if not (cell / "config.json").exists():
                write_json(cell / "config.json", {**identity(), "device": f"cuda:{gpu}", "samples": 2000, "seed": 20260714,
                           "input_sha256": {str(path): sha256(path) for path in paths}, "wrapper_sha256": sha256(__file__)})
            official_call(root, "run_multiscale_sae_patient_bootstrap.py", ["--manifest", manifest, "--task-index", row["task_index"],
                          "--device", f"cuda:{gpu}", "--concepts", root / "results/manifest/concepts_matrix.csv",
                          "--patient-manifest", root / "results/manifest/split.csv", "--output-root", output,
                          "--bootstrap-samples", "2000", "--bootstrap-seed", "20260714"], cell / "official_bootstrap.log")
            print(f"공식 환자 bootstrap 완료: {int(row['task_index'])+1}/{len(rows)}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker, gpu) for gpu in range(2)]
        for future in futures:
            future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "bootstrap"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    (audits if args.stage == "audit" else bootstrap)(args.root.resolve())
