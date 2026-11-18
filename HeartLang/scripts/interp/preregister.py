"""Freeze the analysis specification using training-only clinical metadata."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from weights import PROJECT, identity, sha256, write_json


def concept_group(name):
    if "Axis" in name:
        return "축"
    if name.startswith("ST_") or name.startswith("QT_") or name.startswith("T_") or name.startswith(("T+_", "T-_")):
        return "ST/재분극"
    if name.startswith(("HR_", "RR_")):
        return "리듬/타이밍"
    if any(part in name for part in ("Amp", "Area", "Balance", "PeakAmpl")):
        return "진폭/전압"
    if any(part in name for part in ("Dur", "Int", "PeakTime", "_On_", "_Off_")):
        return "전도/간격"
    return None


def run(root):
    target = root / "preregistration.json"
    if target.exists():
        raise FileExistsError(f"Preserving preregistration: {target}")
    stage0 = root / "stage0" / "config.json"
    if not json.loads(stage0.read_text())["passed"]:
        raise RuntimeError("Stage zero has not passed")
    raw_root = PROJECT / "data/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
    metadata_path = raw_root / "ptbxl_database.csv"
    features_path = PROJECT / "data/ptb-xl-plus-1.0.1/features/12sl_features.csv"
    description_path = features_path.with_name("feature_description.csv")
    metadata = pd.read_csv(metadata_path, index_col="ecg_id")
    split = np.where(metadata.strat_fold <= 8, "train", np.where(metadata.strat_fold == 9, "val", "test"))
    patient_splits = pd.DataFrame({"patient": metadata.patient_id.to_numpy(), "split": split})
    overlaps = int((patient_splits.groupby("patient").split.nunique() > 1).sum())
    if overlaps:
        raise RuntimeError(f"Patient split overlap: {overlaps}")
    features = pd.read_csv(features_path, index_col="ecg_id").reindex(metadata.index)
    training = features.loc[metadata.strat_fold <= 8]
    concepts, excluded = [], []
    for name in features.columns:
        group = concept_group(name)
        if group is None or any(part in name for part in ("Morph", "Found", "Count")):
            continue
        values = pd.to_numeric(training[name], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        fraction = float(1 - finite.mean())
        if fraction > .20 or not finite.any() or np.std(values[finite]) == 0:
            excluded.append({"name": name, "train_missing_fraction": fraction,
                             "reason": "over_20pct_missing_or_constant_in_train"})
        else:
            concepts.append({"name": name, "group": group, "train_missing_fraction": fraction})
    config = {
        **identity(), "status": "frozen_before_stage1_predictions",
        "root": str(root), "raw_root": str(raw_root),
        "inputs": {str(path): sha256(path) for path in (metadata_path, features_path, description_path, stage0)},
        "cohort": {"records": len(metadata), "train": int(sum(split == "train")),
                   "val": int(sum(split == "val")), "test": int(sum(split == "test")),
                   "cross_split_patients": overlaps, "order": "ptbxl_database.csv order; original task selection order",
                   "splits": "strat_fold 1-8 / 9 / 10", "fold10_authorization": "explicit current user instruction"},
        "arms": ["A0", "v2_own"], "layers": [0, 3, 6, 8, 11], "dimension": 768,
        "preprocessing": {"sampling_rate": 100, "leads": 12, "word_samples": 96, "word_slots": 256,
                          "waveforms": "native records100; scalar StandardScaler fitted on task training waveforms in sample-major/time/channel order",
                          "tokenizers": "unmodified QRSTokenizer A0 and A0prime_v2 with configs/a0prime.yaml; raw quality sidecars before scaling",
                          "v2_input": "continuous v2 words multiplied by own_mask"},
        "stage1": {"task": "PTB-XL superdiagnostic", "percentages": [1, 10, 100], "seed": 0,
                   "subset": "random.Random(0).sample(range(train_count), floor(train_count * fraction))",
                   "pooling": "mean of nonpadding final backbone output tokens after final LayerNorm; exclude CLS",
                   "estimator": "independent binary sklearn LogisticRegression, C=1, liblinear, max_iter=4000, tol=1e-6, no class weights",
                   "feature_scaling": "StandardScaler fitted on selected training records only",
                   "metric": "test macro AUROC over all five superclass labels",
                   "reference": {"A0_1": .7693, "v2_own_1": .8000, "A0_10": .8550},
                   "stop": "stop if v2_own 1% <= A0 1%, or either 1% score differs from its reference by >= .05"},
        "extraction": {"hook": "FFN input plus FFN output at each selected block; post-block residual before final LayerNorm",
                       "primary_pooling": "nonpadding token mean, channel ID > 0; CLS excluded",
                       "sensitivity_pooling": ["12 concatenated per-lead means, zero for absent leads", "CLS"],
                       "record_dtype": "float32", "train_token_dtype": "float16",
                       "train_token_storage": "packed nonpadding tokens with record offsets; no validation/test token dumps",
                       "empty_record": "zero pooled vector; retain row and report count"},
        "concepts": concepts, "excluded_concepts": excluded,
        "concept_selection": "continuous feature names mapped by fixed rules, <=20% nonfinite and nonzero variance in folds 1-8 only; no test filtering",
        "concept_missing": "training-mean imputation and training standardization; same values shared by both arms",
        "ridge": {"alpha_grid": [0.001, .01, .1, 1, 10, 100, 1000, 10000, 100000],
                  "selection": "best validation R2 independently per concept, tie chooses smaller alpha",
                  "feature_scaling": "training-only StandardScaler per arm/layer/pooling",
                  "metrics": ["test_R2", "test_abs_Pearson_r"], "primary_pooling": "token_mean"},
        "sae": {"kind": "BatchTopK", "input_scaling": "train-token dimensionwise mean/std",
                "preactivation": "ReLU", "decoder_constraint": "unit columns after every update; project gradients onto unit-norm tangent",
                "expansions": [1, 4, 8, 16, 32], "first_expansion": 8, "k": 96,
                "sensitivity": "k=max(1,N//64)", "seeds": [4311, 4312, 4313],
                "steps": 8000, "batch_size": 256, "optimizer": "Adam", "learning_rate": .0003,
                "gate": "validation standardized reconstruction R2 >= .90 and dead-feature fraction < .20",
                "dead_definition": "zero positive activations over ordered validation nonpadding tokens",
                "feature_selection_records": 4096, "feature_selection_seed": 4311,
                "feature_selection": "same training record subset; max absolute pooled-activation correlation per concept",
                "evaluation_order": "original record order, then token order; BatchTopK over fixed batches of 256 valid tokens; encode once before bootstrap",
                "coverage": "fraction of concepts with test abs_r >= .20",
                "reproducibility": "top 256 non-dead directions by validation activation frequency; signed cosine Hungarian matching per seed pair; 100 random-pairing permutations",
                "pooling": "same primary and sensitivity definitions as dense representations",
                "outside_first_expansion": "report measured GPU-time estimate and defer execution"},
        "bootstrap": {"replicates": 2000, "seed": 4311, "unit": "fold10 patient",
                      "paired": "same patients and weights for both arms and all layers; include every record of sampled patients",
                      "interval": "percentile 2.5/97.5", "difference": "v2_own minus A0",
                      "group_summary": "equal-weight mean over preregistered concepts in each group",
                      "zero_in_interval": "report no detected difference; no claim of equivalence",
                      "sae_seed_summary": "average three SAE-seed scores within each draw; also report paired cells"},
        "limits": ["separately pretrained backbones, one pretraining seed per arm",
                   "v2 also changes baseline correction and VQ reconstruction objective; cannot isolate segmentation alone",
                   "12SL concepts are automatic measurements; axes use prescribed linear metrics despite circular geometry",
                   "user cohort, concepts and token-level pooling differ from the original InterpBench cohort",
                   "checkpoint manifests are identified by saved path; original manifest hashes not bundled"],
        "protocol_source": "https://arxiv.org/html/2607.27404v1",
        "protocol_repository_found": "https://github.com/JayDuan123/2027-kdd-ECG-InterpBench",
        "protocol_precedence": "follow explicit user definitions, record departures from published protocol",
    }
    write_json(target, config)
    target.chmod(0o444)
    write_json(root / "preregistration_receipt.json", {"sha256": sha256(target), "path": str(target)})
    print(f"사전등록 고정: 개념 {len(concepts)}개, 학습 결측/상수 제외 {len(excluded)}개, 환자 분할 중복 {overlaps}명", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    run(parser.parse_args().root.resolve())
