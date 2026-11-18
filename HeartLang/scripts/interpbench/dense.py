"""Run the official fixed-ridge, native-coordinate, and random controls."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

from adapter import configure_torch, ordered_hash
from common import DEFAULT_ROOT, identity, sha256, write_json


def main(root, name, layer, device):
    import torch
    official = root / "interpbench"
    sys.path.insert(0, str(official))
    sys.path.insert(0, str(official / "scripts"))
    from benchmark_v1.accessibility_calibration import columnwise_pearson, feature_concept_correlations, fit_ridge_predictions, ranked_feature_indices, selected_coordinate_predictions
    from benchmark_v1.multiscale_sae import read_csv, standardized_concepts
    from benchmark_v1.sae_reconciliation.batchtopk_sae import BatchTopKSAE
    from run_accessibility_calibration_worker import encode_random_dictionary, normalized_dense

    configure_torch()
    torch.manual_seed(0)
    atlas = root / "results/probe_features" / name
    output = root / "dense" / name / f"layer_{layer:02d}"
    if (output / "complete.json").exists():
        return
    if output.exists():
        raise FileExistsError(output)
    complete = json.loads((atlas / "complete.json").read_text())
    path = atlas / f"layer_{layer:02d}_mean.npy"
    if sha256(path) != complete["files"][path.name]:
        raise ValueError("Dense input feature hash differs")
    records = read_csv(atlas / "records.csv")
    expected = json.loads((root / "preparation/manifest/complete.json").read_text())["ordered_ecg_id_split_sha256"]
    if ordered_hash(records) != expected:
        raise ValueError("Dense row alignment differs")
    acts = np.load(path, mmap_mode="r")
    split = np.asarray([row["split"] for row in records])
    train, val, test = [np.flatnonzero(split == item) for item in ("train", "val", "test")]
    semantic = np.sort(np.random.default_rng(20260714).choice(train, 4096, replace=False))
    concepts, names, _, _ = standardized_concepts([row["ecg_id"] for row in records], read_csv(root / "results/manifest/concepts_matrix.csv"), split == "train")
    families = {row["concept_id"]: row["family"] for row in read_csv(official / "configs/concepts.csv") if row["main"] == "yes"}
    train_acts = np.asarray(acts[train], dtype=np.float32)
    mean = np.mean(train_acts, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.std(train_acts, axis=0, dtype=np.float64).astype(np.float32)
    model = BatchTopKSAE(768, 6144, 96).to(device)
    model.set_normalisation(torch.from_numpy(mean).to(device), torch.from_numpy(scale).to(device))
    del train_acts
    output.mkdir(parents=True)
    inputs = [root / "preregistration.json", atlas / "complete.json", path, atlas / "records.csv", root / "results/manifest/concepts_matrix.csv",
              official / "benchmark_v1/accessibility_calibration.py", official / "scripts/run_accessibility_calibration_worker.py"]
    write_json(output / "config.json", {**identity(), "model": name, "layer": layer, "device": device,
                 "settings": json.loads((root / "preregistration.json").read_text())["dense"],
                 "input_sha256": {str(item): sha256(item) for item in inputs}, "wrapper_sha256": sha256(__file__),
                 "ordered_ecg_id_split_sha256": expected, "normalizer_source": "official train mean/std formula and original BatchTopKSAE.set_normalisation, no trained SAE required"})
    started = time.monotonic()
    concept_rows, summaries, saved = [], [], {"concepts": np.asarray(names), "test_record_rows": test}

    def record(method, seed, predictions, selected=None):
        correlations = np.abs(columnwise_pearson(concepts[test], predictions))
        prefix = f"{method}_{seed}"
        saved[prefix+"_predictions"] = np.asarray(predictions, dtype=np.float32)
        if selected is not None:
            saved[prefix+"_selected"] = selected
        for index, concept in enumerate(names):
            concept_rows.append({"model": name, "layer": layer, "method": method, "projection_seed": seed,
                                 "concept": concept, "family": families[concept], "test_abs_r": float(correlations[index]),
                                 "selected_coordinate": "" if selected is None else int(selected[index])})
        for family in ["ALL"]+list(dict.fromkeys(families[item] for item in names)):
            mask = np.asarray([family == "ALL" or families[item] == family for item in names])
            values = correlations[mask]
            summaries.append({"model": name, "layer": layer, "method": method, "projection_seed": seed, "family": family,
                              "concepts": len(values), "mean_test_abs_r": float(values.mean()), "coverage_020": float((values >= .2).mean())})

    dense_train = normalized_dense(model, acts, train)
    dense_val = normalized_dense(model, acts, val)
    dense_test = normalized_dense(model, acts, test)
    _, prediction = fit_ridge_predictions(dense_train, concepts[train], dense_val, dense_test, alpha=10.)
    record("ridge", -1, prediction)
    semantic_lookup = np.searchsorted(train, semantic)
    selected = ranked_feature_indices(feature_concept_correlations(dense_train[semantic_lookup], concepts[semantic]))[0]
    record("native_coordinate", -1, selected_coordinate_predictions(dense_test, selected), selected)
    del dense_train, dense_val, dense_test
    for seed in range(930000, 930020):
        train_codes = encode_random_dictionary(model, acts, semantic, 256, device, seed)
        selected = ranked_feature_indices(feature_concept_correlations(train_codes, concepts[semantic]))[0]
        del train_codes
        test_codes = encode_random_dictionary(model, acts, test, 256, device, seed)
        record("random_dictionary", seed, selected_coordinate_predictions(test_codes, selected), selected)
        del test_codes
        print(f"dense 기준선 {name}/층{layer}: 무작위 투영 {seed-929999}/20 완료", flush=True)
    for filename, data in (("concepts.csv", concept_rows), ("summary.csv", summaries)):
        with (output / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
    np.savez_compressed(output / "predictions.npz", **saved)
    write_json(output / "complete.json", {**identity(), "config_sha256": sha256(output / "config.json"), "seconds": time.monotonic()-started,
                 "outputs": {filename: sha256(output / filename) for filename in ("concepts.csv", "summary.csv", "predictions.npz")}})
    print(f"dense 기준선 완료: {name}/층{layer}, {time.monotonic()-started:.1f}초", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    main(args.root.resolve(), args.model, args.layer, args.device)
