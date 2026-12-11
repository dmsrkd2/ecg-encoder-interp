"""Aggregate every frozen cell with the official common-scale functions."""
import argparse
import itertools
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from common import DEFAULT_ROOT, PROJECT, identity, sha256, write_json
from grid import read_csv, write_csv
from policy import active_manifest, amendment


def official_functions(root):
    previous = sys.path[:]
    try:
        sys.path[:] = [str(root / "interpbench")] + [item for item in previous if Path(item or ".").resolve() != PROJECT]
        from scripts.summarize_multiscale_sae_patient_bootstrap import interval, log_auc, paired_p_value
        from scripts.analyze_multiscale_sae_inference import bh_adjust
        return interval, log_auc, paired_p_value, bh_adjust
    finally:
        sys.path[:] = previous


def summarize(root, output):
    interval, log_auc, paired_p_value, bh_adjust = official_functions(root)
    entry = amendment(root)
    rows = read_csv(active_manifest(root))
    if len(rows) != 300:
        raise ValueError("The complete 300-cell grid is required")
    registry = {row["concept_id"]: row["family"] for row in read_csv(root / "interpbench/configs/concepts.csv") if row["main"] == "yes"}
    cache, signatures, fidelity = {}, set(), []
    input_paths = [root / "preregistration.json", active_manifest(root)]
    for row in rows:
        folder = root / "results/multiscale_sae/patient_bootstrap" / f"task_{int(row['task_index']):06d}"
        metadata_path, archive_path = folder / "test_patient_bootstrap.json", folder / "test_patient_bootstrap.npz"
        metadata = json.loads(metadata_path.read_text())
        if metadata["status"] != "complete" or metadata["config_hash"] != row["config_hash"]:
            raise ValueError("Patient-bootstrap identity differs from its frozen cell")
        signatures.add(tuple(metadata[key] for key in ("patient_id_hash", "patient_cluster_hash", "bootstrap_design_hash", "patient_bootstrap_protocol", "n_patients", "bootstrap_samples", "bootstrap_seed")))
        if len(signatures) != 1 or int(metadata["bootstrap_samples"]) != 2000 or int(metadata["bootstrap_seed"]) != 20260714:
            raise ValueError("All 300 cells must use identical patient resamples")
        key = (row["model"], int(row["layer"]), int(row["expansion_E"]), int(row["seed"]))
        if key in cache:
            raise ValueError("Duplicate cell")
        values = {}
        with np.load(archive_path, allow_pickle=False) as archive:
            for metric in ("recon_R2", "semantic_alignment", "concept_coverage_020"):
                distribution = np.asarray(archive[metric], dtype=np.float64)
                if distribution.shape != (2000,) or not np.isfinite(distribution).all():
                    raise ValueError("Incomplete or nonfinite bootstrap distribution")
                values[("ALL", metric)] = (float(archive["observed_"+metric]), distribution)
            names = archive["concept_names"].tolist()
            if len(names) != 49 or set(names) != set(registry):
                raise ValueError("Clinical concept support differs")
            raw = np.abs(np.asarray(archive["concept_correlation"], dtype=np.float64))
            observed = np.abs(np.asarray(archive["observed_concept_correlation"], dtype=np.float64))
            for family in ("RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"):
                selected = np.asarray([registry[name] == family for name in names])
                values[(family, "semantic_alignment")] = (float(observed[selected].mean()), raw[:, selected].mean(1))
                values[(family, "concept_coverage_020")] = (float((observed[selected] >= .20).mean()), (raw[:, selected] >= .20).mean(1))
        cache[key] = values
        metrics = json.loads(Path(row["metrics"]).read_text())
        val = metrics["validation"]
        fidelity.append({"model": row["model"], "layer": key[1], "E": key[2], "seed": key[3],
                         "R2": val["recon_R2"], "dead": val["dead_fraction"], "L0": val["mean_l0"],
                         "pass": val["recon_R2"] >= .90 and val["dead_fraction"] < .20})
        input_paths.extend([metadata_path, archive_path, Path(row["metrics"])])
    config = output / "config.json"
    if not config.exists():
        write_json(config, {**identity(), "wrapper_sha256": sha256(__file__), "include_all_cells": True,
                   "input_sha256": {str(path): sha256(path) for path in input_paths}, "patient_signature": list(next(iter(signatures))),
                   "official_functions": ["log_auc", "interval", "paired_p_value", "bh_adjust"],
                   "averaging": "Equal five depths and three frozen SAE seeds, shared five-width trapezoidal log-scale integration; no fidelity exclusion."})
    model_rows, family_rows, scale_rows, layer_rows, contrasts, family_contrasts, layer_contrasts = [], [], [], [], [], [], []
    saved_profiles = {}
    models, layers, expansions, seeds = entry["models"], entry["layers"], entry["expansions"], entry["sae_seeds"]
    metric_keys = list(next(iter(cache.values())))
    pairs = [("trained_v2_minus_A0", 1, 0), ("random_v2_minus_A0", 3, 2), ("trained_A0_minus_random_A0", 0, 2),
             ("trained_v2_minus_random_v2", 1, 3), ("trained_A0_minus_random_v2", 0, 3), ("trained_v2_minus_random_A0", 1, 2)]

    def compare(profiles, family, metric, layer=None):
        result = []
        for label, left, right in pairs:
            point = profiles[models[left]][0]-profiles[models[right]][0]
            distribution = profiles[models[left]][1]-profiles[models[right]][1]
            low, high = interval(distribution)
            result.append({"comparison": label, "family": family, "metric": metric, "layer": "ALL" if layer is None else layer,
                           "difference": float(point), "ci_low": low, "ci_high": high, "p_two_sided": paired_p_value(distribution), "q_bh": "",
                           "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("양의 차이" if low > 0 else "음의 차이")})
        for item, adjusted in zip(result, bh_adjust(np.asarray([item["p_two_sided"] for item in result]))):
            item["q_bh"] = float(adjusted)
        point = (profiles[models[1]][0]-profiles[models[0]][0])-(profiles[models[3]][0]-profiles[models[2]][0])
        distribution = (profiles[models[1]][1]-profiles[models[0]][1])-(profiles[models[3]][1]-profiles[models[2]][1])
        low, high = interval(distribution)
        result.append({"comparison": "difference_of_differences", "family": family, "metric": metric, "layer": "ALL" if layer is None else layer,
                       "difference": float(point), "ci_low": low, "ci_high": high, "p_two_sided": paired_p_value(distribution), "q_bh": "",
                       "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("학습 백본의 차이가 더 큼" if low > 0 else "무작위 백본의 차이가 더 큼")})
        return result

    for family, metric in metric_keys:
        profiles, per_layer = {}, {layer: {} for layer in layers}
        for model in models:
            points, distributions = [], []
            for expansion in expansions:
                values = [cache[(model, layer, expansion, seed)][(family, metric)] for layer in layers for seed in seeds]
                point = float(np.mean([item[0] for item in values]))
                distribution = np.mean([item[1] for item in values], axis=0)
                points.append(point)
                distributions.append(distribution)
                low, high = interval(distribution)
                scale_rows.append({"model": model, "family": family, "metric": metric, "E": expansion, "point": point, "ci_low": low, "ci_high": high, "cells": 15})
            point = float(log_auc(np.asarray(points)))
            distribution = log_auc(np.stack(distributions))
            profiles[model] = (point, distribution)
            low, high = interval(distribution)
            summary = {"model": model, "family": family, "metric": metric, "auc": point, "ci_low": low, "ci_high": high, "cells": 75}
            (model_rows if family == "ALL" else family_rows).append(summary)
            saved_profiles[f"{model}_{family}_{metric}"] = distribution.astype(np.float32)
            for layer in layers:
                items = [[cache[(model, layer, expansion, seed)][(family, metric)] for seed in seeds] for expansion in expansions]
                point = float(log_auc(np.asarray([np.mean([item[0] for item in group]) for group in items])))
                distribution = log_auc(np.stack([np.mean([item[1] for item in group], axis=0) for group in items]))
                per_layer[layer][model] = (point, distribution)
                low, high = interval(distribution)
                layer_rows.append({"model": model, "layer": layer, "family": family, "metric": metric, "auc": point, "ci_low": low, "ci_high": high, "cells": 15})
        (contrasts if family == "ALL" else family_contrasts).extend(compare(profiles, family, metric))
        for layer in layers:
            layer_contrasts.extend(compare(per_layer[layer], family, metric, layer))
    fidelity_rows = []
    for model in models:
        selected = [item for item in fidelity if item["model"] == model]
        layer_scales = [[item for item in selected if item["layer"] == layer and item["E"] == expansion] for layer in layers for expansion in expansions]
        group_pass = [np.mean([item["R2"] for item in group]) >= .90 and np.mean([item["dead"] for item in group]) < .20 for group in layer_scales]
        fidelity_rows.append({"model": model, "cells": len(selected), "layer_scale_groups": len(layer_scales),
                              "fidelity_pass_fraction": float(np.mean(group_pass)),
                              "per_seed_cell_pass_fraction": float(np.mean([item["pass"] for item in selected])),
                              "R2_below_090_fraction": float(np.mean([item["R2"] < .90 for item in selected])),
                              "mean_dead_fraction": float(np.mean([item["dead"] for item in selected])), "mean_L0": float(np.mean([item["L0"] for item in selected]))})
    stability = [row for path in (root / "results").glob("audit_*/stability_model_profiles.csv") for row in read_csv(path)]
    dense_rows = [row for path in (root / "dense").glob("*/layer_*/summary.csv") for row in read_csv(path) if row["family"] == "ALL"]
    dense_comparison = []
    for method in ("ridge", "native_coordinate", "random_dictionary"):
        def score(model):
            selected = [row for row in dense_rows if row["model"] == model and row["method"] == method]
            expected = 100 if method == "random_dictionary" else 5
            if len(selected) != expected:
                raise ValueError(f"Incomplete dense controls: {model}/{method}")
            return float(np.mean([float(row["mean_test_abs_r"]) for row in selected]))
        trained = score(models[1])-score(models[0])
        random_deltas = [score(models[3]+(f"_init{seed}" if seed else ""))-score(models[2]+(f"_init{seed}" if seed else "")) for seed in (0, 1, 2)]
        dense_comparison.append({"method": method, "trained_delta": trained, "random_delta_mean": float(np.mean(random_deltas)),
                                 "random_delta_init_sd": float(np.std(random_deltas, ddof=1)), "difference_of_differences": trained-float(np.mean(random_deltas))})
    for filename, content in (("model_auc.csv", model_rows), ("family_auc.csv", family_rows), ("matched_scale.csv", scale_rows),
                              ("layer_auc.csv", layer_rows), ("model_contrasts.csv", contrasts), ("family_contrasts.csv", family_contrasts),
                              ("layer_family_contrasts.csv", layer_contrasts), ("fidelity_fractions.csv", fidelity_rows),
                              ("stability_auc.csv", stability), ("dense_learning_comparison.csv", dense_comparison)):
        if not content:
            raise ValueError(f"Missing required result table: {filename}")
        write_csv(output / filename, content)
    np.savez_compressed(output / "profile_distributions.npz", **saved_profiles)
    write_json(output / "complete.json", {**identity(), "config_sha256": sha256(config), "cells": len(cache), "fidelity_excluded_cells": 0,
               "output_sha256": {path.name: sha256(path) for path in output.iterdir() if path.is_file() and path.name != "complete.json"}})


def main(root, output=None):
    if output is None:
        summarize(root, root / "results/all_cells_summary")
    else:
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise FileExistsError(f"Summary destination must be new or empty: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".interpbench-") as staging:
            summary = Path(staging) / "summary"
            summarize(root, summary)
            summary.replace(output)
    print("300셀 전부의 공통 다섯 폭 AUC·환자 신뢰구간·모델 간 차이·개념 그룹·dense 비교 집계 완료", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-dir", type=Path, help="Publish the completed summary in a new or empty directory.")
    args = parser.parse_args()
    main(args.root.resolve(), args.output_dir)
