"""Apply the preregistered official-split superdiagnostic connection check."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from common import DEFAULT_ROOT, PROJECT, identity, sha256, write_json
from adapter import rows, suffix


def main(root):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    from tempfile import TemporaryDirectory

    for arm in ("A0", "v2_own"):
        atlas = root / "results/probe_features" / suffix(arm, None)
        complete = json.loads((atlas / "complete.json").read_text())
        if sha256(atlas / "layer_11_mean.npy") != complete["files"]["layer_11_mean.npy"]:
            raise ValueError("Final-layer feature hash differs from the completed atlas")

    sys.path.insert(0, str(PROJECT / "HeartLang"))
    from scripts.a0prime.prepare_downstream_npy import ptb_selection
    raw_root = PROJECT / "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    raw_root = raw_root.resolve()
    with TemporaryDirectory(dir=root) as temporary:
        _, frame, labels = ptb_selection(raw_root, "superdiagnostic", Path(temporary))
    records = rows(root)
    lookup = {int(value): i for i, value in enumerate(frame.index)}
    chosen = np.asarray([i for i, row in enumerate(records) if int(row["ecg_id"]) in lookup])
    y = np.asarray(labels)[[lookup[int(records[i]["ecg_id"])] for i in chosen]]
    split = np.asarray([records[i]["split"] for i in chosen])
    train, test = split == "train", split == "test"
    output = root / "sanity"
    if (output / "gate.json").exists():
        return json.loads((output / "gate.json").read_text())["passed"]
    if output.exists():
        raise FileExistsError(output)
    output.mkdir()
    paths = [root / "preregistration.json", root / "results/manifest/split.csv", raw_root / "ptbxl_database.csv", raw_root / "scp_statements.csv"]
    for arm in ("A0", "v2_own"):
        paths.append(root / "results/probe_features" / suffix(arm, None) / "layer_11_mean.npy")
    write_json(output / "config.json", {**identity(), "input_sha256": {str(path): sha256(path) for path in paths},
                "settings": json.loads((root / "preregistration.json").read_text())["sanity"],
                "selected_records": len(chosen), "split_counts": {name: int(sum(split == name)) for name in ("train", "val", "test")}})
    results = []
    for arm in ("A0", "v2_own"):
        model = suffix(arm, None)
        features = np.load(root / "results/probe_features" / model / "layer_11_mean.npy", mmap_mode="r")[chosen]
        scaler = StandardScaler().fit(features[train])
        x_train, x_test = scaler.transform(features[train]), scaler.transform(features[test])
        predictions = np.empty((int(sum(test)), 5))
        iterations = []
        for label in range(5):
            estimator = LogisticRegression(C=1., solver="liblinear", max_iter=4000, tol=1e-6, random_state=0)
            estimator.fit(x_train, y[train, label])
            predictions[:, label] = estimator.predict_proba(x_test)[:, 1]
            iterations.append(int(estimator.n_iter_.max()))
        aucs = roc_auc_score(y[test], predictions, average=None)
        result = {"model": model, "macro_auroc": float(aucs.mean()), "label_aurocs": aucs.tolist(), "iterations": iterations}
        results.append(result)
        np.savez_compressed(output / f"{model}_predictions.npz", probabilities=predictions, labels=y[test], record_rows=chosen[test])
        print(f"정상 동작 확인: {model}, test macro-AUROC={result['macro_auroc']:.6f}", flush=True)
    passed = results[1]["macro_auroc"] > results[0]["macro_auroc"]
    write_json(output / "gate.json", {**identity(), "passed": passed, "config_sha256": sha256(output / "config.json"),
                "results": results, "reason": "학습 v2가 A0보다 높음" if passed else "학습 v2가 A0보다 높지 않아 지시한 멈춤 조건에 도달"})
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    raise SystemExit(0 if main(parser.parse_args().root.resolve()) else 2)
