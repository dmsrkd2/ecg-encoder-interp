"""Compare seed-0, epoch-30 VQ and eight-axis backbones on the original Phase 2 test sets."""
import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from axis_vq.continuous_ptb import sha
from axis_vq.direct8_full_manifest import TRAIN_SHA
from axis_vq.matched_three_eval import BASE, DEFAULT_REPO
from axis_vq.prime8_compare import PERCENTAGES, TASKS, load_probe
from axis_vq.prime8_eval import expect
from reference.verify import bundled_commit

REFERENCE = "004dc900599dd9378863fdb2cb1a05b33ddb522e"
TRAINING_REVISION = "70a732c573ecbfc8e5f9caca6a02c6ad1738ecd2"
# Fixed historical checkpoint-30.pth digests in phase2/results/full_workflow/paused_for_epoch30.json.
BASELINES = {
    "vq_a0": ("A0", "none", "c36b8a15e644468d8263496a85c0ee7e2b38886d40fbaa7307a6ab03527bae4e"),
    "vq_v2": ("A0prime_v2", "own", "86595ebd521f9c90ab87ed345192c6d40ddb1a79289b8eeb4f88ad6d279111c7"),
}
HEADER = {
    "vq_a0": "A0 VQ", "vq_v2": "A0′ v2 VQ",
    "axes_a0": "A0 8축", "axes_v2": "A0′ v2 8축",
}


def read(path):
    return json.loads(path.read_text())


def score_source(repo):
    # Use exactly the ID normalization, checked pairing, and ROC definitions of the published Phase 2 aggregate.
    bundled_commit(repo)
    path = repo / "scripts/a0prime/aggregate.py"
    if sha(path) != "41995c000f056558443d2c3fbb2636c7c205a11fb9a80cb4b01d99edcd99bd20":
        raise ValueError(f"Expected the historical epoch-30 scorer at {path}")
    sys.path.insert(0, str(repo))
    from scripts.a0prime import aggregate
    if Path(aggregate.__file__).resolve() != path.resolve():
        raise ValueError("A different Phase 2 scorer was imported")
    return aggregate


def new_source(run, arm, variant, mask):
    eval_dir = run / "eval"
    freeze_path = eval_dir / "freeze.json"
    freeze = read(freeze_path)
    expect(freeze, dict(arm=arm, variant=variant, input_mask=mask, epoch=30, teacher_epochs=100,
                        teacher_records=80004, training_records=720031, reference_commit=REFERENCE,
                        seed=0, seeds=[0], teacher_split="val", backbone_split="train",
                        protocol_sha256=sha(run / "protocol.json")), freeze_path)
    backbone = run / "backbone/paper8_complete.json"
    expect(read(backbone), dict(arm=arm, stage="backbone", split="train", budget="full", records=720031,
                                epochs=30, updates=42180, checkpoint_sha256=freeze["model_sha256"],
                                teacher_sha256=freeze["teacher_sha256"]), backbone)
    teacher = run / "teacher/paper8_complete.json"
    expect(read(teacher), dict(arm=arm, stage="teacher", split="val", budget="full", records=80004,
                               epochs=100, updates=15600, checkpoint_sha256=freeze["teacher_sha256"]), teacher)
    expect(freeze["training_receipt_sha256"], dict(teacher=sha(teacher), backbone=sha(backbone)), freeze_path)
    complete_path = eval_dir / "complete.json"
    complete = read(complete_path)
    expect(complete, dict(arm=arm, seed=0, count=len(TASKS)*len(PERCENTAGES),
                          model_sha256=freeze["model_sha256"], freeze_sha256=sha(freeze_path)), complete_path)
    grid = {f"{task}/{pct}/seed_0" for task in TASKS for pct in PERCENTAGES}
    if set(complete["cells"]) != grid or set(freeze["tasks"]) != set(TASKS) or set(freeze["percentages"]) != set(PERCENTAGES):
        raise ValueError(f"Expected the complete original 18-cell probe grid in {eval_dir}")
    return eval_dir / "artifacts/results" / f"replay_{variant}_{mask}", variant, mask, freeze["model_sha256"], complete["cells"]


def score_cell(sources, task, percent, aggregate):
    first = None
    scores = {}
    for arm, (root, variant, mask, digest, receipts) in sources.items():
        cell = root / "linprobe" / task / str(percent) / "seed_0"
        cfg = read(cell / "config.json")
        expect(cfg, dict(variant=variant, input_mask=mask, git_commit=REFERENCE, smoke=False, seed=0,
                         warmup_epochs=10, world=1), cell)
        if read(cell / "complete.json")["reused_from"] is not None:
            raise ValueError(f"Probe was reused from a different run at {cell}")
        if arm in BASELINES:
            source = cfg["pretrain_source"]
            expect(source, dict(epoch=30, schedule_epochs=200, git_commit=TRAINING_REVISION), cell)
            expect(source["manifests"]["train_records"], dict(sha256=TRAIN_SHA), cell)
        pred, splits, schedule, prediction_hash = load_probe(root, digest, task, percent, 0, aggregate.load_npz)
        if receipts is not None:
            expect(receipts[f"{task}/{percent}/seed_0"], dict(config_sha256=sha(cell / "config.json"),
                   receipt_sha256=sha(cell / "complete.json"), predictions_sha256=prediction_hash), cell)
        schedule.update({key: cfg[key] for key in ("accumulation", "microbatch", "world")})
        if first is None:
            first = pred
            first_splits, first_schedule = splits, schedule
            labels = pred[2]
            positive = labels.sum(axis=0)
            keep = (positive >= 10) & (positive < len(labels))
            if not keep.any():
                raise ValueError(f"No eligible labels for {task}")
        else:
            aggregate.checked_pair(first, pred)
            if (splits, schedule) != (first_splits, first_schedule):
                raise ValueError(f"Different train/validation/test split or probe schedule at {cell}")
        aucs = aggregate.auc_by_label(labels, pred[3])
        scores[f"{arm}_primary_macro_auroc"] = float(aucs[keep].mean())
        scores[f"{arm}_all_label_macro_auroc"] = float(aucs.mean()) if np.isfinite(aucs).all() else None
    return dict(task=task, percent=percent, seed=0, test_records=len(labels), eligible_labels=int(keep.sum()),
                all_labels=labels.shape[1], **scores)


def publish(rows, output):
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# HeartLang 네 모델 선형 평가", "",
             "모든 모델의 교사는 MIMIC 검증 분할 80,004건으로 100에포크를 학습했다. "
             "백본은 훈련 분할 720,031건에서 200에포크 학습률 일정을 적용한 30에포크 체크포인트를 사용했다.", "",
             "표는 시드 0으로 학습한 선형 분류기의 시험 macro-AUROC다. 검증 성능으로 분류기 체크포인트를 선택했다. "
             "각 과제에서 시험 양성 10건 이상, 음성 1건 이상인 라벨의 AUROC를 평균했다.", "",
             "CSV에는 전체 라벨의 평균도 포함했다. 시험에서 AUROC가 정의되지 않는 라벨이 있으면 해당 평균을 빈칸으로 두었다.", "",
             "| 과제 | 훈련 라벨 | 시험 기록 | 평가 라벨 | " + " | ".join(HEADER.values()) + " |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        cols = [row["task"], f"{row['percent']}%", f"{row['test_records']:,}", str(row["eligible_labels"])]
        cols.extend(f"{row[arm + '_primary_macro_auroc']:.4f}" for arm in HEADER)
        lines.append("| " + " | ".join(cols) + " |")
    with tempfile.TemporaryDirectory(dir=output) as tmp_dir:
        tmp = Path(tmp_dir)
        with (tmp / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            scores = [f"{arm}_{metric}_macro_auroc" for metric in ("primary", "all_label") for arm in HEADER]
            writer = csv.DictWriter(stream, fieldnames=["task", "percent", "seed", "test_records",
                                                        "eligible_labels", "all_labels", *scores])
            writer.writeheader()
            writer.writerows(rows)
        (tmp / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for name in ("comparison.csv", "comparison.md"):
            (tmp / name).replace(output / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("a0-run", "v2-run", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--phase2-root", type=Path, default=Path(os.environ.get("HEARTLANG_PHASE2", BASE / "phase2")))
    parser.add_argument("--reference-repo", type=Path, default=Path(os.environ.get("HEARTLANG_EPOCH30", DEFAULT_REPO)))
    args = parser.parse_args()
    aggregate = score_source(args.reference_repo.resolve(strict=True))
    phase = args.phase2_root.resolve(strict=True)
    sources = {
        key: (phase / "results" / f"full_ep30_{variant}_{mask}", variant, mask, checkpoint, None)
        for key, (variant, mask, checkpoint) in BASELINES.items()
    }
    sources["axes_a0"] = new_source(args.a0_run.resolve(strict=True), "axes_a0", "A0", "none")
    sources["axes_v2"] = new_source(args.v2_run.resolve(strict=True), "axes_v2", "A0prime_v2", "own")
    if len({value[3] for value in sources.values()}) != 4:
        raise ValueError("Expected four distinct frozen backbones")
    rows = [score_cell(sources, task, pct, aggregate) for pct in PERCENTAGES for task in TASKS]
    publish(rows, args.output.resolve())


if __name__ == "__main__":
    main()
