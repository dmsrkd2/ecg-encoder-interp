"""Replay the six epoch-30 linear probes with the continuous-axis A0prime_v2 own backbone."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess

import numpy as np

from axis_vq.continuous_gates import SHARED
from axis_vq.continuous_ptb import PCTS, SEEDS, atomic_json, sha


VARIANT = "A0prime_v2"
MASK = "own"
ARM = "A0prime_v2_own_shared8_teacher_backbone"
HISTORICAL = "full_ep30_A0prime_v2_own"
TASKS = ("ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm", "cpsc2018", "csn")


def read(path):
    return json.loads(path.read_text())


def expect(actual, fields, artifact):
    for key, value in fields.items():
        if actual.get(key) != value:
            raise ValueError(f"{artifact}: expected {key}={value!r}, got {actual.get(key)!r}")


def freeze_training(checkpoint):
    import torch

    backbone = checkpoint.parent
    teacher = backbone.parent / "teacher"
    model_hash = sha(checkpoint)
    teacher_hash = sha(teacher / "teacher.pth")
    axes = {"shared_axes": list(SHARED), "include_rel": False}
    for folder, stage, records, epochs, digest in (
            (teacher, "teacher", 80004, 100, teacher_hash),
            (backbone, "backbone", 124998, 30, model_hash)):
        identity = read(folder / "config.json")["identity"]
        updates = records // 512 * epochs
        expect(identity, {"stage": stage, "budget": "full", "provisional": False, "records": records,
                          "epochs": epochs, "effective_batch": 512, "total_updates": updates}, folder)
        expect(identity["axis_config"], axes, folder)
        expect(read(folder / "complete.json"), {"stage": stage, "budget": "full", "provisional": False,
                                                "updates": updates, "checkpoint_sha256": digest}, folder)
    teacher_id = read(teacher / "config.json")["identity"]
    expect(identity, {"arm": ARM, "teacher_sha256": teacher_hash, "axis_config": teacher_id["axis_config"],
                      "axes_profile_sha256": teacher_id["axes_profile_sha256"]}, backbone)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expect(ck, {"identity": identity, "epoch": 30, "step": updates}, checkpoint)
    settings, params = ck["args"], ck["model"]
    if (getattr(settings, "tokenizer_variant", None), getattr(settings, "input_mask", None)) != (VARIANT, MASK):
        raise ValueError("Backbone export must identify A0prime_v2 own for the downstream loader")
    layers = {k.split(".")[2] for k in params if k.startswith("transformer.layers.")}
    if (layers != {str(i) for i in range(12)} or params["cls_token"].shape != (768,)
            or params["lm_head.weight"].shape != (len(SHARED), 768)):
        raise ValueError("Expected the 12-layer, 768-dimensional HeartLang backbone and eight-axis head")
    return dict(stage="frozen_student", arm=ARM, variant=VARIANT, input_mask=MASK, epoch=30,
                model_sha256=model_hash, teacher_sha256=teacher_hash, selected_shared=list(SHARED),
                teacher_records=80004, training_records=124998, axes_profile_sha256=identity["axes_profile_sha256"],
                teacher_config_sha256=sha(teacher / "config.json"), backbone_config_sha256=sha(backbone / "config.json"))


def runner_from(repo):
    path = repo / "scripts/a0prime/experiment.py"
    spec = spec_from_file_location("prime8_reference_experiment", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_cache(cache):
    summary = read(cache / "cache_summary.json")
    expect(summary, {"variant": VARIANT}, cache)
    for split in ("train", "val", "test"):
        rows = summary["splits"][split]["rows"]
        for suffix in ("data", "own_mask"):
            file = cache / f"{split}_{suffix}.npy"
            array = np.load(file, mmap_mode="r", allow_pickle=False)
            if array.shape != (rows, 256, 96):
                raise ValueError(f"Unexpected {file} shape: {array.shape}")


def initialize(output, root, freeze, runner):
    if output == root or output in root.parents or root in output.parents:
        raise ValueError("Use a dedicated output outside the shared historical artifact root")
    work = output / "artifacts"
    with runner.stage_lock(output):
        recorded = output / "freeze.json"
        if recorded.is_file():
            if read(recorded) != freeze:
                raise ValueError(f"Different model or evaluation configuration in {output}")
        elif work.exists():
            raise ValueError("Existing evaluation artifacts have no matching model freeze")
        else:
            atomic_json(recorded, freeze)
        work.mkdir(exist_ok=True)
        for name in ("manifests", "caches"):
            link, source = work / name, (root / name).resolve(strict=True)
            if not link.exists() and not link.is_symlink():
                link.symlink_to(source, target_is_directory=True)
            if link.resolve(strict=True) != source:
                raise ValueError(f"Unexpected replay source {link}")
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "probe"))
    parser.add_argument("--reference-repo", type=Path, required=True)
    parser.add_argument("--phase2-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--percentages", nargs="+", type=int, choices=PCTS, default=PCTS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.workers < 0 or args.action == "probe" and (not args.checkpoint or not args.output):
        parser.error("probe requires --checkpoint and --output; --workers must be nonnegative")
    repo = args.reference_repo.resolve(strict=True)
    root = args.phase2_root.resolve(strict=True)
    runner = runner_from(repo)
    if args.action == "probe":
        checkpoint = args.checkpoint.resolve(strict=True)
        freeze = freeze_training(checkpoint)
        freeze.update(reference_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                      replay_runner_sha256=sha(Path(runner.__file__)), finetune_runner_sha256=sha(repo / "run_class_finetuning.py"),
                      shared_root=str(root), tasks=list(TASKS), percentages=list(PCTS), seeds=list(SEEDS))
        work = initialize(args.output.resolve(), root, freeze, runner)
    jobs = 0
    for task in args.tasks:
        dataset, subdir, _, _ = runner.TASKS[task]
        cache = root / "caches" / f"{dataset}_QRS_{VARIANT}" / subdir
        check_cache(cache)
        for pct in args.percentages:
            for seed in args.seeds:
                historical = root / "results" / HISTORICAL / "linprobe" / task / str(pct) / f"seed_{seed}"
                cfg = read(historical / "config.json")
                expect(cfg, {"stage": "linprobe", "run": HISTORICAL, "variant": VARIANT, "input_mask": MASK,
                             "world": 1, "task": task, "percent": pct, "seed": seed, "epochs": 100,
                             "warmup_epochs": 10}, historical)
                if Path(cfg["cache"]).resolve(strict=True) != cache.resolve(strict=True):
                    raise ValueError(f"Historical probe and replay use different caches for {task}")
                jobs += 1
                if args.action == "audit":
                    continue
                replay = argparse.Namespace(stage="linprobe", smoke=False, budget="full", root=work,
                                            variant=VARIANT, input_mask=MASK, micro=cfg["microbatch"],
                                            gpus=1, workers=args.workers, replay_backbone=checkpoint,
                                            plan=False, reuse_from=None, pretrain_epoch=None)
                # The reference CLI exposes historical A0 replay only. Its shared prepare/execute
                # APIs also handle v2 cache selection, own masking and downstream arm verification.
                _, prepared, _, _ = runner.prepare(replay, task, pct, seed)
                fields = ("effective_batch", "accumulation", "microbatch", "world", "epochs", "warmup_epochs", "count")
                expect(prepared, {k: cfg[k] for k in fields}, historical)
                expect(prepared, {"run": "replay_A0prime_v2_own", "variant": VARIANT, "input_mask": MASK}, historical)
                if prepared["input_checkpoint"]["sha256"] != freeze["model_sha256"]:
                    raise ValueError("Backbone changed after freeze")
                if {k: v["sha256"] for k, v in prepared["manifests"].items()} != {
                        k: v["sha256"] for k, v in cfg["manifests"].items()}:
                    raise ValueError(f"Replay and historical probe use different record IDs for {task}/{pct}")
                runner.execute(replay, task, pct, seed)
    print(f"{args.action} complete for {jobs} matched probes", flush=True)


if __name__ == "__main__":
    main()
