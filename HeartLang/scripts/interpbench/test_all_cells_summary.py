"""Check complete-grid inference against constant analytic model profiles."""
import contextlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np

from common import DEFAULT_ROOT, write_json
from grid import read_csv, write_csv
from policy import active_manifest, amendment
from summarize_all import main


def test_constant_profiles_keep_dead_cells():
    real = DEFAULT_ROOT
    entry = amendment(real)
    names = [row["concept_id"] for row in read_csv(real / "interpbench/configs/concepts.csv") if row["main"] == "yes"]
    with tempfile.TemporaryDirectory(prefix="interpbench_all_cell_test_") as directory:
        root = Path(directory)
        (root / "interpbench").symlink_to(real / "interpbench", target_is_directory=True)
        write_json(root / "preregistration.json", {"amendments": [entry]})
        rows = read_csv(active_manifest(real))
        coefficients = dict(zip(entry["models"], (.10, .20, .30, .50)))
        for row in rows:
            task = int(row["task_index"])
            metric_path = root / "metrics" / f"{task}.json"
            row["metrics"] = str(metric_path)
            write_json(metric_path, {"validation": {"recon_R2": .95, "dead_fraction": .99, "mean_l0": 96.}})
            folder = root / "results/multiscale_sae/patient_bootstrap" / f"task_{task:06d}"
            write_json(folder / "test_patient_bootstrap.json", {"status": "complete", "config_hash": row["config_hash"],
                       "patient_id_hash": "shared", "patient_cluster_hash": "shared", "bootstrap_design_hash": "shared",
                       "patient_bootstrap_protocol": "patient_cluster_v2", "n_patients": 2862, "bootstrap_samples": 2000, "bootstrap_seed": 20260714})
            value = coefficients[row["model"]]
            np.savez_compressed(folder / "test_patient_bootstrap.npz", recon_R2=np.full(2000, .95), observed_recon_R2=.95,
                                semantic_alignment=np.full(2000, value), observed_semantic_alignment=value,
                                concept_coverage_020=np.full(2000, float(value >= .20)), observed_concept_coverage_020=float(value >= .20),
                                concept_names=np.asarray(names), concept_correlation=np.full((2000, 49), value), observed_concept_correlation=np.full(49, value))
        write_csv(active_manifest(root), rows)
        for kind, models in (("trained", entry["models"][:2]), ("random", entry["models"][2:])):
            write_csv(root / f"results/audit_{kind}/stability_model_profiles.csv", [{"model": model, "multiscale_stability_auc": .2,
                      "multiscale_subspace_auc": .3, "n_layer_scale_cells": 25} for model in models])
        for seed in (None, 0, 1, 2):
            if seed is None:
                models = entry["models"][:2]
            else:
                models = [model+(f"_init{seed}" if seed else "") for model in entry["models"][2:]]
            for model in models:
                for layer in entry["layers"]:
                    summaries = []
                    for method, count in (("ridge", 1), ("native_coordinate", 1), ("random_dictionary", 20)):
                        for replicate in range(count):
                            summaries.append({"model": model, "layer": layer, "method": method, "family": "ALL", "mean_test_abs_r": .5, "replicate": replicate})
                    write_csv(root / "dense" / model / f"layer_{layer:02d}/summary.csv", summaries)
        with contextlib.redirect_stdout(io.StringIO()):
            main(root)
        output = root / "results/all_cells_summary"
        complete = json.loads((output / "complete.json").read_text())
        assert complete["cells"] == 300 and complete["fidelity_excluded_cells"] == 0
        fractions = read_csv(output / "fidelity_fractions.csv")
        assert all(float(row["fidelity_pass_fraction"]) == 0 for row in fractions)
        for row in read_csv(output / "model_auc.csv"):
            if row["metric"] == "semantic_alignment":
                assert np.isclose(float(row["auc"]), coefficients[row["model"]])
                assert np.isclose(float(row["ci_low"]), coefficients[row["model"]])
        differences = [row for row in read_csv(output / "model_contrasts.csv") if row["metric"] == "semantic_alignment"]
        expected = {"trained_v2_minus_A0": .10, "random_v2_minus_A0": .20, "difference_of_differences": -.10}
        for row in differences:
            if row["comparison"] in expected:
                value = expected[row["comparison"]]
                assert np.isclose(float(row["difference"]), value)
                assert np.isclose(float(row["ci_low"]), value) and np.isclose(float(row["ci_high"]), value)
        assert len(read_csv(output / "layer_family_contrasts.csv")) == 455
        print("검증 통과: 충실도 미달 300셀 전부 포함, 다섯 폭 상수 AUC, 환자 CI, 네 모델 차이와 두 차이의 차이")


if __name__ == "__main__":
    test_constant_profiles_keep_dead_cells()
