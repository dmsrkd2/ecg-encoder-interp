"""Replay the two epoch-30 VQ linear probes or aggregate their 108 seed-specific predictions."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path


HEARTLANG = Path(__file__).resolve().parents[2]
BUNDLE = HEARTLANG.parent / "experiments/heartlang-matched-three"
BUDGET = "full_ep30"
ARMS = (("A0", "none"), ("A0prime_v2", "own"))
TASKS = ("cpsc2018", "csn", "ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm")
PERCENTAGES = (100, 10, 1)
SEEDS = (0, 1, 2)


def fit_probes(root):
    # The historical runner validates the pretraining epoch/arm, checks fixed subset IDs,
    # resumes interrupted probes and verifies completed outputs before reusing them.
    sys.path.insert(0, str(BUNDLE))
    from axis_vq.paper8_eval import reference_runner

    runner = reference_runner(BUNDLE / "reference/epoch30")
    for variant, mask in ARMS:
        config = root / "results" / f"full_{variant}_{mask}" / "pretrain/config.json"
        settings = json.loads(config.read_text())
        if settings["epochs"] != 200:
            raise ValueError(f"The epoch-30 backbone must use the 200-epoch pretraining schedule: {config}")
        args = argparse.Namespace(stage="linprobe", root=root, variant=variant, input_mask=mask,
                                  budget="full", pretrain_epoch=30, smoke=False, replay_backbone=None,
                                  reuse_from=None, plan=False, gpus=1, micro=64, workers=4)
        for task in TASKS:
            for pct in PERCENTAGES:
                for seed in SEEDS:
                    runner.execute(args, task, pct, seed)


def predictions(results, arm, task, percent, seed):
    variant, mask = arm
    return results / f"{BUDGET}_{variant}_{mask}/predictions" / task / str(percent) / f"seed_{seed}/linear.npz"


def aggregate_grid(root, output):
    sys.path.insert(0, str(HEARTLANG))
    from scripts.a0prime import aggregate

    results = root / "results"
    # Refuse partial grids before spending time on bootstrap resampling.
    for pct in PERCENTAGES:
        for task in TASKS:
            for arm in ARMS:
                for seed in SEEDS:
                    path = predictions(results, arm, task, pct, seed)
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing epoch-30 linear-probe predictions: {path}")

    rows = []
    for pct in PERCENTAGES:
        for task in TASKS:
            inputs, scores, digests = None, [[], []], {}
            for seed in SEEDS:
                for i, arm in enumerate(ARMS):
                    path = predictions(results, arm, task, pct, seed)
                    current = aggregate.load_npz(path)
                    if inputs is None:
                        inputs = current
                    else:
                        aggregate.checked_pair(inputs, current)
                    scores[i].append(current[3])
                    digests[str(path.relative_to(results))] = aggregate.sha256(path)
            ids, names, labels, _ = inputs
            row = dict(task=task, pct=pct, method="linear", candidate="A0prime_v2_own",
                       seeds=list(SEEDS), test_records=len(ids), input_sha256=digests,
                       sorted_test_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())
            row.update(aggregate.measures(labels, names, *scores, bootstrap=2000))
            rows.append(row)
            print(f"Scored {task} {pct}% across three classifier seeds", flush=True)
    report = dict(budget=BUDGET, rows=rows, provenance=dict(
        scorer_sha256=aggregate.sha256(Path(aggregate.__file__)), bootstrap_replicates=2000,
        bootstrap_seed=0, bootstrap_unit="record", primary_positive_cutoff=10))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    Path(handle.name).replace(output)
    print(f"Saved {len(rows)} paired conditions to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "probe", "aggregate"),
                        help="Print the grid, fit epoch-30 probes and aggregate, or score existing predictions")
    parser.add_argument("--artifact-root", type=Path, default=os.environ.get("HEARTLANG_ARTIFACT_ROOT"),
                        help="Phase 2 root containing checkpoints, caches, manifests and results")
    parser.add_argument("--output", type=Path, help="Aggregate JSON (default: results/full_ep30/diagnostic_epoch30.json)")
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(dict(stage="linprobe", budget=BUDGET, epoch=30, backbone_schedule_epochs=200,
                              arms=[dict(variant=v, input_mask=m) for v, m in ARMS], tasks=TASKS,
                              percentages=PERCENTAGES, classifier_seeds=SEEDS, probes=108,
                              epochs=100, warmup_epochs=10, gpus=1, microbatch_cap=64), indent=2))
        return
    if args.artifact_root is None:
        parser.error("set --artifact-root or HEARTLANG_ARTIFACT_ROOT")
    root = args.artifact_root.resolve(strict=True)
    output = args.output or root / "results" / BUDGET / "diagnostic_epoch30.json"
    if output.suffix != ".json":
        parser.error("--output must name a JSON file")
    if args.action == "probe":
        fit_probes(root)
    aggregate_grid(root, output)


if __name__ == "__main__":
    main()
