"""Replay the six seed-zero linear probes for a verified paper-split eight-axis backbone."""

import argparse
import os
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from axis_vq.continuous_gates import SHARED
from axis_vq.continuous_ptb import PCTS, atomic_json, sha
from axis_vq.matched_three_eval import BASE, DEFAULT_REPO, check_cache
from axis_vq.paper8_train import BACKBONE_CSV, STAGES, TEACHER_CSV, check_protocol
from axis_vq.prime8_eval import TASKS, expect, initialize, read, runner_from
from reference.verify import bundled_commit


REFERENCE = "004dc900599dd9378863fdb2cb1a05b33ddb522e"
CELL_CONFIG = ("epochs", "warmup_epochs", "world", "effective_batch", "accumulation", "microbatch", "count")
SPLITS = {"train", "val", "test", "train_indices", "train_subset_ids"}


def reference_runner(repo):
    # All replay code (model, loader, optimizer, metric and launcher) must match the historical probes.
    snapshot = bundled_commit(repo)
    if snapshot is not None:
        if snapshot != REFERENCE:
            raise ValueError(f"Expected epoch-30 sources at {repo}")
        runner = runner_from(repo)

        def source_revision(command, *, cwd, text):
            # The historical runner asks Git for the source revision. Bundled sources
            # have verified Git blobs and may live outside a Git checkout.
            if command != ["git", "rev-parse", "HEAD"] or Path(cwd) != repo or not text:
                raise ValueError(f"Unexpected revision lookup in the epoch-30 runner: {command}")
            return snapshot

        runner.subprocess = SimpleNamespace(check_output=source_revision, run=subprocess.run, STDOUT=subprocess.STDOUT)
        return runner
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if commit != REFERENCE:
        raise ValueError(f"Expected epoch-30 reference {REFERENCE} at {repo}")
    subprocess.run(["git", "diff", "--quiet", REFERENCE, "--", "*.py", "configs/a0prime.yaml"],
                   cwd=repo, check=True)
    return runner_from(repo)


def freeze_backbone(args):
    import torch

    hashes, configs, receipts = {}, {}, {}
    profile_hash = sha(args.run / "data/axes_profile.json")
    target_hash = sha(args.run / "data/targets/complete.json")
    teacher_config = None
    for stage, manifest_hash in (("teacher", TEACHER_CSV), ("backbone", BACKBONE_CSV)):
        spec = STAGES[stage]
        folder = args.run / stage
        checkpoint = folder / (stage + ".pth")
        checkpoint_hash = hashes[stage] = sha(checkpoint)
        configs[stage] = sha(folder / "config.json")
        identity = read(folder / "config.json")["identity"]
        native = read(folder / "complete.json")
        paper = read(folder / "paper8_complete.json")
        receipts[stage] = sha(folder / "paper8_complete.json")
        steps = spec["records"] // 512 * spec["epochs"]
        settings = dict(stage=stage, budget="full", seed=0, arm=args.arm, tokenizer_variant=args.variant,
                        input_mask=args.input_mask, records=spec["records"], epochs=spec["epochs"],
                        split=spec["split"], official_manifest_sha256=spec["official_manifest_sha256"],
                        manifest_sha256=manifest_hash, used_studies_sha256=spec["ordered_ids"],
                        protocol_sha256=args.protocol_sha256)
        expect(identity, dict(**settings, provisional=False, total_updates=steps, effective_batch=512,
                              microbatch=32, axes_profile_sha256=profile_hash,
                              paper8_inputs_sha256=sha(folder / "paper8_inputs.json")), folder)
        expect(identity["axis_config"], dict(shared_axes=list(SHARED), include_rel=False), folder)
        expect(native, dict(checkpoint_sha256=checkpoint_hash, updates=steps, provisional=False,
                            stage=stage, budget="full", axes_profile_sha256=profile_hash), folder)
        expect(paper, dict(**settings, checkpoint_sha256=checkpoint_hash, config_sha256=configs[stage],
                           updates=steps, target_receipt_sha256=target_hash, profile_sha256=profile_hash,
                           full_ordered_studies_sha256=spec["ordered_ids"]), folder)
        if stage == "teacher":
            teacher_config = identity["axis_config"]
        else:
            expect(identity, dict(axis_config=teacher_config, teacher_sha256=hashes["teacher"]), folder)
            expect(paper, dict(teacher_sha256=hashes["teacher"], teacher_receipt_sha256=receipts["teacher"]), folder)
    ck = torch.load(checkpoint, map_location="meta", mmap=True, weights_only=False)
    expect(ck, dict(epoch=30, step=steps, identity=identity), checkpoint)
    model = ck["model"]
    layers = {key.split(".")[2] for key in model if key.startswith("transformer.layers.")}
    if ((ck["args"].tokenizer_variant, ck["args"].input_mask) != (args.variant, args.input_mask)
            or layers != {str(i) for i in range(12)} or model["cls_token"].shape != (768,)
            or model["lm_head.weight"].shape != (len(SHARED), 768)):
        raise ValueError(f"Unexpected eight-axis backbone export at {checkpoint}")
    return checkpoint, dict(stage="frozen_student", arm=args.arm, variant=args.variant, input_mask=args.input_mask,
                            epoch=30, teacher_epochs=100, teacher_records=80004, training_records=720031,
                            teacher_split="val", backbone_split="train", teacher_sha256=hashes["teacher"],
                            model_sha256=hashes["backbone"], training_config_sha256=configs,
                            training_receipt_sha256=receipts, protocol_sha256=args.protocol_sha256,
                            axes_profile_sha256=profile_hash, source_run=str(args.run), seed=0, seeds=[0],
                            tasks=list(TASKS), percentages=list(PCTS))


def comparable_options(config, runner):
    # Device and loader concurrency can differ during the read-only CPU audit.
    options = runner.signature(config)["params"]
    omit = {"--device", "--num_workers"}
    return [val for pos, val in enumerate(options) if val not in omit and (not pos or options[pos - 1] not in omit)]


def replay_cell(args, runner, work, task, pct, checkpoint):
    suffix = Path(task) / str(pct) / "seed_0"
    source = f"full_ep30_{args.variant}_{args.input_mask}"
    other_source = "full_ep30_A0prime_v2_own" if args.variant == "A0" else "full_ep30_A0_none"
    historical = args.phase2_root / "results" / source / "linprobe" / suffix
    original = read(historical / "config.json")
    expected = dict(stage="linprobe", task=task, percent=pct, seed=0, input_mask=args.input_mask,
                    variant=args.variant, git_commit=REFERENCE, epochs=100, warmup_epochs=10, world=1)
    expect(original, dict(**expected, run=source), historical)
    read_only = args.action != "probe"
    if args.action == "audit":
        checkpoint = args.phase2_root / "checkpoints" / f"full_{args.variant}_{args.input_mask}" / "pretrain/checkpoint-30.pth"
        if runner.cached_sha(checkpoint) != original["input_checkpoint"]["sha256"]:
            raise ValueError(f"Historical baseline checkpoint changed for {source}")
    opts = argparse.Namespace(stage="linprobe", root=work, variant=args.variant, input_mask=args.input_mask,
                              replay_backbone=checkpoint, micro=original["microbatch"], budget="full", smoke=False,
                              gpus=0 if read_only else 1, workers=args.workers, plan=False, reuse_from=None, pretrain_epoch=None)
    _, cfg, cell, outputs = runner.prepare(opts, task, pct, 0)
    expect(cfg, dict(**expected, run=f"replay_{args.variant}_{args.input_mask}"), cell)
    expect(cfg, {key: original[key] for key in CELL_CONFIG}, cell)
    dataset, subdir, _, _ = runner.TASKS[task]
    family = dataset + "_QRS" + ("" if args.variant == "A0" else "_" + args.variant)
    cache_tail = Path("caches") / family / subdir
    if (comparable_options(cfg, runner) != comparable_options(original, runner)
            or Path(cfg["cache"]).resolve(strict=True) != (args.phase2_root / cache_tail).resolve(strict=True)
            or Path(original["cache"]).parts[-len(cache_tail.parts):] != cache_tail.parts):
        raise ValueError(f"Historical probe options or cache changed for {suffix}")
    alternate = read(args.phase2_root / "results" / other_source / "linprobe" / suffix / "config.json")
    split_hashes = {k: v["sha256"] for k, v in cfg["manifests"].items()}
    for baseline in (original, alternate):
        if set(split_hashes) != SPLITS or split_hashes != {k: v["sha256"] for k, v in baseline["manifests"].items()}:
            raise ValueError(f"Historical training subset or downstream splits changed for {suffix}")
    return opts, cfg, cell, outputs


def validated_cell(cell, outputs, expected_config, runner):
    cfg = read(cell / "config.json")
    receipt = read(cell / "complete.json")
    config_hash = sha(cell / "config.json")
    expect(receipt, dict(config_sha256=config_hash, reused_from=None), cell)
    actual, expected = runner.signature(cfg), runner.signature(expected_config)
    # Audit prepared parameters on CPU and allow the configured loader worker count.
    actual["params"], expected["params"] = comparable_options(cfg, runner), comparable_options(expected_config, runner)
    if actual != expected or set(receipt["outputs"]) != set(outputs):
        raise ValueError(f"Unmatched completed probe at {cell}")
    for kind, path in outputs.items():
        output = receipt["outputs"][kind]
        # Retain the artifact role, arm, task, fraction, seed and filename when relocating.
        if Path(output["path"]).parts[-7:] != path.parts[-7:]:
            raise ValueError(f"{kind} receipt points to another probe at {cell}")
        expect(output, dict(sha256=runner.cached_sha(path)), cell)
    cache = Path(expected_config["cache"])
    with np.load(outputs["predictions"], allow_pickle=False) as predictions:
        for field, name in (("labels", "test_labels"), ("record_ids", "test_record_ids"), ("class_names", "class_names")):
            baseline = np.load(cache / (name + ".npy"), allow_pickle=False)
            if not np.array_equal(baseline, predictions[field]):
                raise ValueError(f"Prediction {field} disagrees with the original ordered test fold at {cell}")
        scores = predictions["probabilities"]
        if (scores.shape != predictions["labels"].shape or not np.isfinite(scores).all()
                or (scores < 0).any() or (scores > 1).any()):
            raise ValueError(f"Invalid prediction matrix at {cell}")
    info = read(outputs["best"].parent / "test_best.json")
    expect(info, dict(checkpoint_sha256=receipt["outputs"]["best"]["sha256"],
                      test_record_ids_sha256=cfg["manifests"]["test"]["sha256"]), cell)
    return dict(config_sha256=config_hash, receipt_sha256=sha(cell / "complete.json"),
                predictions_sha256=receipt["outputs"]["predictions"]["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify", "probe"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase2-root", type=Path, default=Path(os.environ.get("HEARTLANG_PHASE2", BASE / "phase2")))
    parser.add_argument("--reference-repo", type=Path, default=Path(os.environ.get("HEARTLANG_EPOCH30", DEFAULT_REPO)))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--percentages", nargs="+", type=int, choices=PCTS, default=PCTS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 0 or len(set(args.tasks)) != len(args.tasks) or len(set(args.percentages)) != len(args.percentages):
        parser.error("workers must be nonnegative and selections must be unique")
    args.run, args.phase2_root, repo = (p.resolve(strict=True) for p in (args.run, args.phase2_root, args.reference_repo))
    _, args.protocol_sha256 = check_protocol(args)
    runner = reference_runner(repo)
    work, checkpoint, freeze = args.phase2_root, None, None
    out = args.run / "eval"
    if args.action != "audit":
        checkpoint, freeze = freeze_backbone(args)
        freeze.update(reference_commit=REFERENCE, replay_runner_sha256=sha(Path(runner.__file__)),
                      finetune_runner_sha256=sha(repo / "run_class_finetuning.py"), shared_root=str(args.phase2_root))
        if args.action == "probe":
            work = initialize(out, args.phase2_root, freeze, runner)
        else:
            saved = read(out / "freeze.json")
            # Data and run directories may have moved since the probe completed.
            expect(saved, {k: v for k, v in freeze.items() if k not in ("source_run", "shared_root")}, out)
            from axis_vq.paper8_eval_compare import new_source
            _, _, _, _, completed = new_source(args.run, args.arm, args.variant, args.input_mask)
    for task in args.tasks:
        dataset, subdir, _, _ = runner.TASKS[task]
        suffix = "" if args.variant == "A0" else "_" + args.variant
        check_cache(args.phase2_root / "caches" / (dataset + "_QRS" + suffix) / subdir, args.variant, args.input_mask)
    for pct in args.percentages:
        for task in args.tasks:
            opts, cfg, cell, outputs = replay_cell(args, runner, work, task, pct, checkpoint)
            if freeze:
                expect(cfg["input_checkpoint"], dict(path=str(checkpoint), sha256=freeze["model_sha256"]), cell)
                if args.action == "probe":
                    runner.execute(opts, task, pct, 0)
                    validated_cell(cell, outputs, cfg, runner)
                else:
                    local = out / "artifacts"
                    result_cell = local / cell.relative_to(work)
                    files = {k: local / p.relative_to(work) for k, p in outputs.items()}
                    proof = validated_cell(result_cell, files, cfg, runner)
                    expect(completed[f"{task}/{pct}/seed_0"], proof, result_cell)
        print(f"{args.action} {args.arm} {pct}% seed 0: {len(args.tasks)} cells", flush=True)
    if args.action != "probe":
        return
    result = work / "results" / f"replay_{args.variant}_{args.input_mask}" / "linprobe"
    with runner.stage_lock(out):
        if any(not (result / task / str(pct) / "seed_0/complete.json").is_file() for task in TASKS for pct in PCTS):
            return
        cells = {}
        for task in TASKS:
            for pct in PCTS:
                _, cfg, cell, outputs = replay_cell(args, runner, work, task, pct, checkpoint)
                expect(cfg["input_checkpoint"], dict(path=str(checkpoint), sha256=freeze["model_sha256"]), cell)
                cells[str(cell.relative_to(result))] = validated_cell(cell, outputs, cfg, runner)
        atomic_json(out / "complete.json", dict(arm=args.arm, seed=0, freeze_sha256=sha(out / "freeze.json"),
                                                model_sha256=freeze["model_sha256"], count=len(cells), cells=cells))


if __name__ == "__main__":
    main()
