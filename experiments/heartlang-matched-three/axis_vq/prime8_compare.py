"""Score frozen Phase 2 probes against the epoch-30 A0′ v2 and direct8 baselines."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from axis_vq.continuous_ptb import atomic_json, sha, test_patients


TASKS = ("ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm", "cpsc2018", "csn")
SEEDS = (0, 1, 2)
PERCENTAGES = (100, 10, 1)
V2_MODEL = "86595ebd521f9c90ab87ed345192c6d40ddb1a79289b8eeb4f88ad6d279111c7"
DIRECT8_MODEL = "9c4df6034f45380873753c8f7c82e04da3cd4b5773ff3c83c38dd8d8888f43d3"


def read(path):
    return json.loads(path.read_text())


def load_probe(root, checkpoint, task, percent, seed, load_npz):
    suffix = Path(task) / str(percent) / f"seed_{seed}"
    run = root / "linprobe" / suffix
    config_path = run / "config.json"
    config = read(config_path)
    receipt = read(run / "complete.json")
    prediction = root / "predictions" / suffix / "linear.npz"
    pred_sha = sha(prediction)
    if (config["input_checkpoint"]["sha256"] != checkpoint or config["run"] != root.name
            or (config["task"], config["percent"], config["seed"]) != (task, percent, seed)
            or config["stage"] != "linprobe" or config["epochs"] != 100
            or receipt["config_sha256"] != sha(config_path)
            or receipt["outputs"]["predictions"]["sha256"] != pred_sha):
        raise ValueError(f"Probe configuration, completion receipt or checkpoint differs at {run}")
    splits = {key: config["manifests"][key]["sha256"] for key in
              ("train_subset_ids", "train_indices", "train", "val", "test")}
    schedule = {key: config[key] for key in ("epochs", "warmup_epochs", "effective_batch", "count")}
    return load_npz(prediction), splits, schedule, pred_sha


def bootstrap_deltas(labels, mean_predictions, groups, aggregate, draws=2000):
    # A group is a fold-10 patient for PTB-XL or a test ECG for CPSC2018/CSN.
    _, group_index = np.unique(groups, return_inverse=True)
    n_groups = int(group_index.max()) + 1
    plans = {arm: [aggregate.ranks(y, p) for y, p in zip(labels.T, values.T)]
             for arm, values in mean_predictions.items()}
    samples = {arm: [] for arm in ("v2", "direct8")}
    rng = np.random.RandomState(0)
    for start in range(0, draws, 32):
        block = min(draws - start, 32)
        selected = rng.randint(n_groups, size=(block, n_groups))
        offsets = (np.arange(block) * n_groups)[:, None]
        counts = np.bincount((selected + offsets).ravel(), minlength=block * n_groups)
        weights = counts.reshape(block, n_groups)[:, group_index]
        aucs = {arm: np.mean([aggregate.weighted_auc(weights, plan) for plan in by_label], axis=0)
                for arm, by_label in plans.items()}
        for arm in samples:
            samples[arm].extend(aucs["combined"] - aucs[arm])
    intervals = {}
    for arm, values in samples.items():
        finite = np.asarray(values)[np.isfinite(values)]
        intervals[arm] = dict(defined=len(finite), draws=draws,
                              interval95=np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None)
    return intervals


def score_setting(task, percent, arms, patients, aggregate):
    reference = None
    predictions, sources = {}, {}
    for arm, (root, digest) in arms.items():
        scores, files = [], []
        for seed in SEEDS:
            pair, splits, schedule, pred_sha = load_probe(root, digest, task, percent, seed, aggregate.load_npz)
            if reference is None:
                reference = pair, splits, schedule
            aggregate.checked_pair(reference[0], pair)
            if (splits, schedule) != reference[1:]:
                raise ValueError(f"Different LP splits or schedules for {arm}/{task}/{percent}/seed_{seed}")
            scores.append(pair[3])
            files.append(pred_sha)
        predictions[arm] = np.stack(scores)
        sources[arm] = files
    ids, names, labels = reference[0][:3]
    positive = labels.sum(axis=0)
    keep = (positive >= 10) & (positive < len(labels))
    if not np.any(keep):
        raise ValueError(f"No test label has at least 10 positives and one negative for {task}")
    y = labels[:, keep]
    averages = {arm: scores.mean(axis=0)[:, keep] for arm, scores in predictions.items()}
    ensemble = {arm: float(aggregate.auc_by_label(y, p).mean()) for arm, p in averages.items()}
    single = {arm: [float(aggregate.auc_by_label(y, p[:, keep]).mean()) for p in scores]
              for arm, scores in predictions.items()}
    is_ptb = task.startswith("ptb_")
    groups = [patients[i] for i in ids] if is_ptb else ids
    bootstrap = bootstrap_deltas(y, averages, groups, aggregate)
    return dict(task=task, percent=percent, records=len(ids), bootstrap_unit="patient" if is_ptb else "record",
                bootstrap_units=len(set(groups)), included=names[keep].tolist(), excluded=names[~keep].tolist(),
                seed_mean_predictions_macro_auroc=ensemble, seed_macro_aurocs=single,
                combined_minus={arm: dict(delta=ensemble["combined"] - ensemble[arm], **interval)
                                for arm, interval in bootstrap.items()},
                splits_sha256=reference[1], schedule=reference[2], prediction_sha256=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("eval", "phase2-root", "direct8", "reference-repo", "ptb-metadata"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference_repo.resolve(strict=True)))
    from scripts.a0prime import aggregate

    freeze = read(args.eval / "freeze.json")
    candidate = args.eval / "artifacts/results/replay_A0prime_v2_own"
    if (freeze["variant"], freeze["input_mask"], freeze["stage"]) != ("A0prime_v2", "own", "frozen_student"):
        raise ValueError("Expected a frozen A0′ v2 own-mask evaluation")
    hashes = dict(combined=freeze["model_sha256"], v2=V2_MODEL, direct8=DIRECT8_MODEL)
    if len(set(hashes.values())) != len(hashes):
        raise ValueError("Candidate and reference models must be distinct")
    patients = test_patients(args.ptb_metadata)
    rows = []
    for task in TASKS:
        subgroup = "ptb" if task.startswith("ptb_") else "cpsc_csn"
        arms = {"combined": (candidate, hashes["combined"]),
                "v2": (args.phase2_root / "results/full_ep30_A0prime_v2_own", V2_MODEL),
                "direct8": (args.direct8 / subgroup / "artifacts/results/replay_A0_none", DIRECT8_MODEL)}
        for percent in PERCENTAGES:
            rows.append(score_setting(task, percent, arms, patients, aggregate))
    counts = dict(combined_teacher=freeze["teacher_records"], combined_backbone=freeze["training_records"],
                  v2_backbone=720031, direct8_backbone=720031)
    result = dict(tasks=rows, seeds=list(SEEDS), model_sha256=hashes, primary_train_percent=100,
                  mimic_training_records=counts,
                  freeze_sha256=sha(args.eval / "freeze.json"), ptb_metadata_sha256=sha(args.ptb_metadata),
                  metric="Macro AUROC of three-seed mean probabilities. At least 10 positives and one negative.",
                  intervals="Pointwise paired percentile intervals. Fixed labels. Discard class-degenerate draws.")
    atomic_json(args.eval / "comparison.json", result)
    lines = ["# A0′ v2와 8축 결합 모델의 선형 평가", "",
             f"결합 모델의 MIMIC 학습 기록은 교사 {counts['combined_teacher']:,}건, "
             f"백본 {counts['combined_backbone']:,}건이다. A0′ v2 단독 및 직접 8축 모델의 백본은 각각 "
             "720,031건을 학습했다. 이 비교에는 사전학습 데이터 규모와 학습 목표의 차이가 함께 반영된다.",
             "",
             "값은 세 시드(0, 1, 2)의 예측 확률을 평균한 뒤 계산한 macro-AUROC다. "
             "동일 시험 기록에서 양성 10건 이상, 음성 1건 이상인 라벨을 사용했다. "
             "차이의 95% 구간은 PTB-XL에서 환자 단위, CPSC2018·CSN에서 기록 단위로 2,000회 짝지어 재표집했다.",
             "", "| 태스크 | 학습 라벨 | A0′ v2 | 8축 | 결합 | 결합 − A0′ v2 [95% 구간] | 결합 − 8축 [95% 구간] |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        auc = row["seed_mean_predictions_macro_auroc"]
        cells = [row["task"], f'{row["percent"]}%', *(f"{auc[k]:.4f}" for k in ("v2", "direct8", "combined"))]
        for arm in ("v2", "direct8"):
            d = row["combined_minus"][arm]
            ci = d["interval95"]
            bounds = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "계산 불가"
            cells.append(f'{d["delta"]:+.4f} {bounds}')
        lines.append("| " + " | ".join(cells) + " |")
    temp = args.eval / "comparison.md.tmp"
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(args.eval / "comparison.md")


if __name__ == "__main__":
    main()
