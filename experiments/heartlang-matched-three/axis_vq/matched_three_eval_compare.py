"""Compare three matched HeartLang models on paired predictions with pointwise 95% intervals."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

from axis_vq.continuous_ptb import PCTS, SEEDS, atomic_json, sha, test_patients
from axis_vq.matched_three_eval import ARMS, BASE, DEFAULT_REPO, DEFAULT_RUN, ORDERED, RECORDS
from axis_vq.prime8_compare import load_probe
from axis_vq.prime8_eval import TASKS, expect, read


PAIRS = (("axes_v2", "vq_v2"), ("axes_v2", "axes_a0"), ("axes_a0", "vq_v2"))
DRAWS = 2000


def percentile(samples):
    values = np.asarray(samples)
    finite = values[np.isfinite(values)]
    return {"defined_draws": len(finite), "total_draws": len(values),
            "interval95": np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else None}


def estimates(y, picks, predictions, groups, aggregate, draws=DRAWS):
    # Every model and class set sees the same resampled patient/record multiplicities.
    _, group = np.unique(groups, return_inverse=True)
    n = int(group.max()) + 1
    models = {}
    samples = {labelset: {arm: [] for arm in ARMS} for labelset in picks}
    cells = {labelset: {} for labelset in picks}
    for arm, stack in predictions.items():
        ensemble = stack.mean(axis=0)
        models[arm] = [aggregate.ranks(y[:, i], ensemble[:, i]) for i in range(y.shape[1])]
        auc = aggregate.auc_by_label(y, ensemble)
        seeds = [aggregate.auc_by_label(y, values) for values in stack]
        for labelset, choice in picks.items():
            cells[labelset][arm] = {"macro_auroc": float(auc[choice].mean()),
                                    "seed_macro_aurocs": [float(x[choice].mean()) for x in seeds]}
    rng = np.random.RandomState(0)
    for start in range(0, draws, 32):
        size = min(draws - start, 32)
        indices = rng.randint(n, size=(size, n)) + np.arange(size)[:, None] * n
        weights = np.bincount(indices.ravel(), minlength=size * n).reshape(size, n)[:, group]
        for arm, ranks in models.items():
            by_label = np.stack([aggregate.weighted_auc(weights, plan) for plan in ranks], axis=1)
            for labelset, choice in picks.items():
                samples[labelset][arm].extend(by_label[:, choice].mean(axis=1))
    results = {}
    for labelset, by_arm in samples.items():
        models_result = cells[labelset]
        differences = {}
        for arm, values in by_arm.items():
            models_result[arm].update(percentile(values))
        for lhs, rhs in PAIRS:
            differences[f"{lhs}_minus_{rhs}"] = dict(
                delta=models_result[lhs]["macro_auroc"] - models_result[rhs]["macro_auroc"],
                **percentile(np.subtract(by_arm[lhs], by_arm[rhs])))
        results[labelset] = dict(models=models_result, differences=differences)
    return results


def freezes(output, repo):
    results = {}
    for arm, (variant, mask) in ARMS.items():
        path = output / arm / "freeze.json"
        freeze = read(path)
        expect(freeze, dict(stage="frozen_student", arm=arm, variant=variant, input_mask=mask, epoch=30,
                            teacher_epochs=100, training_records=RECORDS, teacher_records=RECORDS,
                            ordered_study_ids_sha256=ORDERED, tasks=list(TASKS), seeds=list(SEEDS),
                            percentages=list(PCTS), replay_runner_sha256=sha(repo / "scripts/a0prime/experiment.py"),
                            finetune_runner_sha256=sha(repo / "run_class_finetuning.py")), path)
        results[arm] = freeze
    if len({v["model_sha256"] for v in results.values()}) != len(ARMS):
        raise ValueError("The three frozen arms must have distinct backbones")
    if len({v["reference_commit"] for v in results.values()}) != 1:
        raise ValueError("Evaluation arms used different downstream code")
    return results


def score_cell(output, frozen, task, pct, patients, aggregate):
    first, baselines = None, None
    sources, predictions = {}, {}
    for arm, freeze in frozen.items():
        name = f"replay_{freeze['variant']}_{freeze['input_mask']}"
        results = output / arm / "artifacts/results" / name
        sources[arm] = []
        values = []
        for seed in SEEDS:
            cell = results / "linprobe" / task / str(pct) / f"seed_{seed}"
            cfg = read(cell / "config.json")
            expect(cfg, {"variant": freeze["variant"], "input_mask": freeze["input_mask"], "seed": seed,
                         "git_commit": freeze["reference_commit"]}, cell)
            if read(cell / "complete.json").get("reused_from") is not None:
                raise ValueError(f"Expected predictions fitted to the new backbone at {cell}")
            pred, splits, schedule, digest = load_probe(results, freeze["model_sha256"], task, pct, seed, aggregate.load_npz)
            schedule.update({k: cfg[k] for k in ("accumulation", "microbatch", "world")})
            if first is None:
                first, baselines = pred, (splits, schedule)
            aggregate.checked_pair(first, pred)
            if baselines != (splits, schedule):
                raise ValueError(f"Different splits or linear probing schedule at {cell}")
            sources[arm].append(digest)
            values.append(pred[3])
        predictions[arm] = np.stack(values)
    ids, names, y = first[:3]
    support = y.sum(axis=0)
    picks = {"primary": (support >= 10) & (support < len(y))}
    is_ptb = task.startswith("ptb_")
    if not is_ptb:
        picks["all_nonconstant"] = (support > 0) & (support < len(y))
    if not all(np.any(mask) for mask in picks.values()):
        raise ValueError(f"Empty label selection in {task}")
    groups = [patients[i] for i in ids] if is_ptb else ids
    values = estimates(y, picks, predictions, groups, aggregate)
    for labelset, mask in picks.items():
        values[labelset].update(included=names[mask].tolist(), excluded=names[~mask].tolist())
    return dict(task=task, percent=pct, records=len(ids), bootstrap_unit="patient" if is_ptb else "record",
                bootstrap_units=len(set(groups)), predictions_sha256=sources, split_hashes=baselines[0],
                schedule=baselines[1], test_positive_counts=dict(zip(names.tolist(), support.tolist())), **values)


def display(item, metric):
    interval = item["interval95"]
    signed = "+" if metric == "delta" else ""
    fmt = lambda x: format(x, signed + ".4f")
    bounds = f"[{fmt(interval[0])}, {fmt(interval[1])}]" if interval else "[미정]"
    return f"{fmt(item[metric])} {bounds}"


def save(output, pct_results, frozen, ptb_hash, stem):
    rows = [row for result in pct_results for row in result["tasks"]]
    result = dict(tasks=rows, percentages=[i["percent"] for i in pct_results], seeds=list(SEEDS),
                  train_records=RECORDS, mimic_ordered_ids_sha256=ORDERED, ptb_metadata_sha256=ptb_hash,
                  freeze_sha256={arm: sha(output / arm / "freeze.json") for arm in ARMS},
                  checkpoint_sha256={arm: value["model_sha256"] for arm, value in frozen.items()},
                  metric="Macro AUROC of three-seed mean probabilities. Primary labels have >=10 positives and >=1 negative.",
                  bootstrap="2,000 paired draws per task. PTB-XL patients, otherwise records. Fixed labels. Percentile 95% intervals; undefined draws omitted.")
    atomic_json(output / f"{stem}.json", result)
    lines = ["# HeartLang 세 모델 선형 평가", "",
             "교사와 백본은 세 모델 모두 동일한 순서의 MIMIC 기록 720,031건으로 각각 100, 30에포크 학습했다. "
             "표의 값은 시드 0·1·2의 예측 확률을 평균해 계산한 시험 macro AUROC와 점별 95% 구간이다. "
             "PTB-XL은 fold 10 환자, CPSC2018·CSN은 시험 기록을 세 모델에 대해 함께 2,000번 재표집했다.", "",
             "주지표는 양성 10건 이상과 음성 1건 이상인 라벨을 포함한다. JSON에는 각 시드 점수, "
             "라벨 목록, 유효 재표집 횟수 및 CPSC2018·CSN의 모든 비상수 라벨 기준 결과도 있다.", "",
             "| 과제 | 훈련 라벨 | v2 VQ | A0 8축 | v2 8축 | v2 8축 − v2 VQ | v2 8축 − A0 8축 | A0 8축 − v2 VQ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        primary = row["primary"]
        vals = [display(primary["models"][arm], "macro_auroc") for arm in ARMS]
        vals.extend(display(primary["differences"][f"{lhs}_minus_{rhs}"], "delta") for lhs, rhs in PAIRS)
        lines.append("| " + " | ".join([row["task"], f"{row['percent']}%", *vals]) + " |")
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False, encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    Path(stream.name).replace(output / f"{stem}.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "eval")
    parser.add_argument("--reference-repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--ptb-metadata", type=Path, default=BASE.parent / "PTB-XL/ptbxl_database.csv")
    parser.add_argument("--percentages", type=int, nargs="+", choices=PCTS, default=PCTS)
    args = parser.parse_args()
    output, repo = args.output.resolve(strict=True), args.reference_repo.resolve(strict=True)
    from reference.verify import bundled_commit
    bundled_commit(repo)
    frozen = freezes(output, repo)
    sys.path.insert(0, str(repo))
    from scripts.a0prime import aggregate
    patients, ptb_hash = test_patients(args.ptb_metadata), sha(args.ptb_metadata)
    done = []
    for pct in dict.fromkeys(args.percentages):
        rows = [score_cell(output, frozen, task, pct, patients, aggregate) for task in TASKS]
        block = {"percent": pct, "tasks": rows}
        save(output, [block], frozen, ptb_hash, f"comparison_{pct}")
        done.append(block)
        print(f"Scored {pct}% for all three models and six tasks", flush=True)
    if set(args.percentages) == set(PCTS):
        done.sort(key=lambda b: PCTS.index(b["percent"]))
        save(output, done, frozen, ptb_hash, "comparison")


if __name__ == "__main__":
    main()
