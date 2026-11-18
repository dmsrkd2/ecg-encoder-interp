"""Freeze the official benchmark settings before HeartLang inference."""
import argparse
import csv
import json
from pathlib import Path

from common import DEFAULT_ROOT, PREVIOUS_ROOT, PROJECT, identity, sha256, write_json


EXPECTED = {
    "A0/backbone_epoch30.pth": "c36b8a15e644468d8263496a85c0ee7e2b38886d40fbaa7307a6ab03527bae4e",
    "A0/vq_hbr_epoch100.pth": "7e5b90c9db04051e42f5b8eefe8ba4bf5d4e4d35a7eb3f56212b6890c3e89cb1",
    "A0prime_v2_own/backbone_epoch30.pth": "86595ebd521f9c90ab87ed345192c6d40ddb1a79289b8eeb4f88ad6d279111c7",
    "A0prime_v2_own/vq_hbr_epoch100.pth": "c571655f66a23ba6339f14430898d6352e513c4635a7a4db0f12874e3cabfe06",
}


def main(root):
    output = root / "preregistration.json"
    if output.exists():
        raise FileExistsError(output)
    gate = json.loads((root / "preparation/manifest/complete.json").read_text())
    if gate["rows"] != 21799 or gate["concepts"] != 49 or gate["cross_split_patients"]:
        raise RuntimeError("Official input gate did not pass")
    registry = root / "interpbench/configs/concepts.csv"
    concepts = [dict(row) for row in csv.DictReader(registry.open()) if row["main"] == "yes"]
    inputs = {}
    for name, expected in EXPECTED.items():
        path = PREVIOUS_ROOT / "weights" / name
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Checkpoint hash differs: {name}")
        inputs[str(path)] = actual
    paths = [registry, root / "results/manifest/split.csv", root / "results/manifest/concepts_matrix.csv",
             root / "preparation/manifest/config.json", PREVIOUS_ROOT / "prepared/raw/complete.json",
             PREVIOUS_ROOT / "prepared/raw/record_ids.npy", PROJECT / "HeartLang/configs/a0prime.yaml"]
    inputs.update({str(path): sha256(path) for path in paths})
    write_json(output, {
        **identity(), "status": "preregistered_before_heartlang_inference", "official_sha": "de4e19d9ee8786eadef9d6530a01d585f933e8fc",
        "environment": {"numpy": "2.3.5", "unit_test_retry": "User approved NumPy 2.3.x after the original NumPy 2.4.4 np.trapz failure; official sources unchanged."},
        "input_sha256": inputs, "concepts": concepts, "cohort": gate,
        "hypothesis": "v2 may make clinical concepts more accessible; compare trained and matched random backbone differences without assuming a positive effect.",
        "preprocessing": {"sample_rate": 100, "source": "PTB-XL filename_lr; verified prior unscaled raw cache",
                          "scaler": "One scalar StandardScaler fitted on all waveform entries of official TRAIN records only; no validation/test fitting.",
                          "tokenizers": ["A0", "A0prime_v2"], "v2_input": "continuous words multiplied by own_mask",
                          "tokenizer_settings": "unmodified HeartLang/configs/a0prime.yaml"},
        "representations": {"trained": ["heartlang_a0", "heartlang_v2own"],
                            "random": ["heartlang_random_a0", "heartlang_random_v2own"], "initialization_seeds": [0, 1, 2],
                            "random_weight_sharing": "Same HeartLang_finetune_base(num_classes=5) initial backbone for both inputs at each seed; canonical state SHA256 over sorted name/dtype/shape/bytes before removing unused lm_head.",
                            "layers_saved": list(range(12)), "layers_analyzed": [0, 3, 6, 8, 11], "dtype": "float32",
                            "pooling": "post-block residual stream mean, exclude CLS and channel ID 0; padding remains in attention",
                            "hook": "feedforward input plus feedforward output, verify layer11 after original final norm equals return_all_tokens"},
        "sanity": {"models": ["heartlang_a0", "heartlang_v2own"], "layer": 11,
                   "input": "preregistered residual-stream record means before final norm",
                   "labels": "Original HeartLang PTB-XL superdiagnostic selection, aligned to official patient splits",
                   "scaler": "train-only StandardScaler on record vectors", "estimator": "per-label L2 LogisticRegression C=1 solver=liblinear max_iter=4000 tol=1e-6 random_state=0",
                   "metric": "test macro AUROC, all five superdiagnostic labels", "stop": "trained v2 AUROC <= trained A0 AUROC"},
        "outliers": {"records": 2000, "split": "train", "sampling_seed": 20260714,
                     "layers": list(range(12)), "models": ["heartlang_a0", "heartlang_v2own"],
                     "definition": "For each layer/dimension, maximum absolute nonpadding word activation divided by median absolute nonpadding word activation; flag ratio >100. A token occurrence exceeds 100 times its dimension median.",
                     "zero_median": "ratio is +inf if max>0; both zero gives 0; serialize nonfinite ratios as null with explicit infinite flag",
                     "precision": "float32 token states in disk memmaps, exact per-dimension median in dimension chunks",
                     "positions": ["first nonpadding word", "word adjacent to padding", "lead ID", "time ID"], "role": "descriptive only; no changes to analysis settings"},
        "sae": {"implementation": "official unchanged BatchTopK training and evaluation", "expansions": [1, 4, 8, 16, 32],
                "d": 768, "k": 96, "seeds": [4311, 4312, 4313], "steps": 8000, "batch_size": 256, "learning_rate": 0.0003,
                "trained_cells": 150, "random_init0_E8_cells": 30, "first_stage": "30 trained E8 cells",
                "fidelity_gate": "validation reconstruction R2 >=0.90 and dead fraction <0.20",
                "stop": "At least 15 of 30 trained E8 cells fail fidelity; skip remaining widths and dependent analyses, report outliers.",
                "semantic_train_limit": 4096, "selection_seed": 20260714, "checkpoint_every": 100,
                "metrics": ["reconstruction R2", "dead fraction", "mean L0", "train-selected single-coordinate test absolute Pearson", "coverage >=0.20", "official seed decoder reproducibility"],
                "bootstrap": {"implementation": "official run_multiscale_sae_patient_bootstrap.py", "samples": 2000, "seed": 20260714, "paired": "same test patient multiplicities for all corresponding cells"}},
        "dense": {"layers": [0, 3, 6, 8, 11], "random_init_seeds": [0, 1, 2],
                  "ridge": "official fit_ridge_predictions, alpha=10, all train records",
                  "native": "official feature_concept_correlations and ranked_feature_indices on the same 4096-record train subset",
                  "random_dictionary": "official encode_random_dictionary: N=6144, k=96, unit Gaussian directions, ReLU, batch top-k; same 20 seeds 930000..930019 for all models/layers",
                  "normalization": "official train-only mean/std and BatchTopK normalise; identical with or without a fitted SAE",
                  "concept_missingness": "official train mean imputation and train standardization; no complete-case filtering",
                  "metrics": ["equal-weight 49-concept mean test absolute Pearson", "coverage >=0.20"],
                  "families": ["RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"]},
        "inference": {"difference": "v2 minus A0; positive means greater accessibility", "learning_comparison": "trained difference minus matched random difference; descriptive with one pretraining run per variant",
                      "claim_rule": "If a difference CI includes zero, report 차이를 확인하지 못했다. Never interpret an unmeasured CI as significant.",
                      "limitations": ["one pretrained checkpoint per variant", "30 of 200 pretraining epochs", "front-end detector/baseline/segmentation and VQ teacher jointly differ", "automatic 12SL and ECGDeli concepts", "padding remains in attention", "official patient split differs from previous strat_fold split"]},
        "resource_limits": {"minimum_free_bytes": 15*1024**3, "max_single_gpu_job_hours": 6,
                            "token_diagnostic_storage": "one backbone at a time; release only disposable diagnostic scratch after aggregate checksum receipt"},
    })
    print(f"분석 설정 사전 등록 완료: {output}, SHA256={sha256(output)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    main(parser.parse_args().root.resolve())
