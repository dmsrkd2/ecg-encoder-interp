"""Evaluate matched 720,031-record HeartLang backbones on the six historical linear probes."""
import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

from axis_vq.continuous_gates import SHARED
from axis_vq.continuous_ptb import PCTS, SEEDS, sha
from axis_vq.prime8_eval import TASKS, expect, initialize, read, runner_from
from reference.verify import bundled_commit


RECORDS = 720031
ORDERED = "f879bc9d23a5ccf0be5c01a61d2f5b789ef20074d6eab0c403db94b104da1ce6"
ORIGINAL = "7d08440b53a3559775bd8ce19a99e7f22f4ecc37c33c5e17f16992d604b96415"
ENRICHED = "5594be9ace2fa06eda0308a54f656b1d53e482d7cec32f3ee23ee6c21fdb5ff5"
ARMS = {"vq_v2": ("A0prime_v2", "own"), "axes_a0": ("A0", "none"), "axes_v2": ("A0prime_v2", "own")}
ROOT = Path(__file__).resolve().parents[1]
BASE = Path(os.environ.get("HEARTLANG_DATA", ROOT / "data" / "heartlang-reproduction")).resolve()
DEFAULT_RUN = Path(os.environ.get("MATCHED_RUN", BASE / "matched-three-720031-v1")).resolve()
DEFAULT_REPO = ROOT / "reference/epoch30"


def training_proof(run, arm):
    import torch

    variant, mask = ARMS[arm]
    vq = arm == "vq_v2"
    root = run / ("standalone-v2" if vq else arm)
    teacher_axis_config = None
    hashes, configs = {}, {}
    for stage, epochs in (("teacher", 100), ("backbone", 30)):
        folder = root / stage
        checkpoint = folder / ("checkpoint.pth" if vq else stage + ".pth")
        config, receipt = read(folder / "config.json"), read(folder / "complete.json")
        configs[stage] = sha(folder / "config.json")
        hashes[stage] = sha(checkpoint)
        expect(receipt, {"stage": stage, "budget": "full", "checkpoint_sha256": hashes[stage]}, folder)
        expected = {"stage": stage, "budget": "full", "records": RECORDS, "epochs": epochs, "seed": 0}
        if vq:
            manifest = config["manifest_sha256"]
            if manifest not in (ORIGINAL, ENRICHED):
                raise ValueError(f"Unknown VQ training manifest: {manifest}")
            provenance = {"manifest_sha256": manifest, "ordered_study_ids_sha256": ORDERED}
            expect(config, dict(**expected, **provenance, variant=variant, schedule_epochs=(100 if stage == "teacher" else 200)), folder)
            expect(receipt, dict(**provenance, records=RECORDS, epoch=epochs, config_sha256=configs[stage]), folder)
            if stage == "teacher":
                expect(config, {"recon_mask": "own"}, folder)
            else:
                expect(config, {"upstream_teacher_sha256": hashes["teacher"], "input_mask": mask}, folder)
                expect(receipt, {"upstream_teacher_sha256": hashes["teacher"]}, folder)
        else:
            identity = config["identity"]
            updates = RECORDS // 512 * epochs
            expect(identity, dict(**expected, arm=arm, used_studies_sha256=ORDERED, tokenizer_variant=variant,
                                  manifest_sha256=ENRICHED, input_mask=mask, provisional=False,
                                  total_updates=updates, effective_batch=512), folder)
            expect(receipt, {"provisional": False, "updates": updates}, folder)
            expect(identity["axis_config"], {"shared_axes": list(SHARED), "include_rel": False}, folder)
            if stage == "teacher":
                teacher_axis_config = identity["axis_config"]
            else:
                expect(identity, {"teacher_sha256": hashes["teacher"], "axis_config": teacher_axis_config}, folder)
    ck = torch.load(checkpoint, map_location="meta", weights_only=False, mmap=True)
    if not vq:
        expect(ck, {"step": updates, "identity": identity}, checkpoint)
    settings, model = ck["args"], ck["model"]
    if (ck["epoch"], getattr(settings, "tokenizer_variant", None), getattr(settings, "input_mask", None)) != (30, variant, mask):
        raise ValueError(f"Backbone export does not match {arm}")
    layers = {k.split(".")[2] for k in model if k.startswith("transformer.layers.")}
    if (layers != {str(i) for i in range(12)} or model["cls_token"].shape != (768,)
            or model["lm_head.weight"].shape != (8192 if vq else len(SHARED), 768)):
        raise ValueError(f"Unexpected backbone architecture at {checkpoint}")
    return checkpoint.resolve(strict=True), dict(
        stage="frozen_student", arm=arm, variant=variant, input_mask=mask, epoch=30, teacher_epochs=100,
        teacher_records=RECORDS, training_records=RECORDS, ordered_study_ids_sha256=ORDERED,
        teacher_sha256=hashes["teacher"], model_sha256=hashes["backbone"], training_config_sha256=configs)


def check_cache(cache, variant, mask):
    summary = read(cache / "cache_summary.json")
    expect(summary, {"variant": variant}, cache)
    for split in ("train", "val", "test"):
        rows = summary["splits"][split]["rows"]
        for name in (("data", "own_mask") if mask == "own" else ("data",)):
            array = np.load(cache / f"{split}_{name}.npy", mmap_mode="r", allow_pickle=False)
            if array.shape != (rows, 256, 96):
                raise ValueError(f"{split}_{name} shape mismatch in {cache}")


def replay(args, arm, runner, repo, shared, output, source_revision=None):
    variant, mask = ARMS[arm]
    audit = args.action == "audit"
    source = f"full_ep30_{variant}_{mask}"
    work = shared
    if not audit:
        checkpoint, freeze = training_proof(args.run_root.resolve(strict=True), arm)
        freeze.update(reference_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                      replay_runner_sha256=sha(Path(runner.__file__)), finetune_runner_sha256=sha(repo / "run_class_finetuning.py"),
                      shared_root=str(shared), tasks=list(TASKS), percentages=list(PCTS), seeds=list(SEEDS))
        if source_revision is not None:
            freeze["historical_reference_commit"] = source_revision
        work = initialize(output / arm, shared, freeze, runner)
    for task in args.tasks:
        dataset, subdir, _, _ = runner.TASKS[task]
        suffix = "" if variant == "A0" else "_" + variant
        check_cache(shared / "caches" / (dataset + "_QRS" + suffix) / subdir, variant, mask)
    count = 0
    for percent in args.percentages:
        for task in args.tasks:
            for seed in args.seeds:
                cell = Path(task) / str(percent) / f"seed_{seed}"
                historical = shared / "results" / source / "linprobe" / cell
                cfg = read(historical / "config.json")
                expected = dict(task=task, percent=percent, seed=seed, stage="linprobe", variant=variant, input_mask=mask,
                                world=1, epochs=100, warmup_epochs=10)
                expect(cfg, dict(**expected, run=source), historical)
                if audit:
                    checkpoint = Path(cfg["input_checkpoint"]["path"]).resolve(strict=True)
                opts = argparse.Namespace(stage="linprobe", smoke=False, budget="full", root=work, variant=variant,
                                          input_mask=mask, micro=cfg["microbatch"], gpus=0 if audit else 1,
                                          workers=args.workers, replay_backbone=checkpoint, plan=False,
                                          reuse_from=None, pretrain_epoch=None)
                _, resolved, _, _ = runner.prepare(opts, task, percent, seed)
                expect(resolved, dict(**expected, run=f"replay_{variant}_{mask}"), cell)
                for key in ("effective_batch", "accumulation", "microbatch", "count"):
                    if cfg[key] != resolved[key]:
                        raise ValueError(f"{key} changed for {arm}/{cell}")
                if Path(resolved["cache"]).resolve(strict=True) != Path(cfg["cache"]).resolve(strict=True):
                    raise ValueError(f"Cache changed for {arm}/{cell}")
                splits = {k: info["sha256"] for k, info in resolved["manifests"].items()}
                alternate = "full_ep30_A0prime_v2_own" if variant == "A0" else "full_ep30_A0_none"
                alternate_cfg = read(shared / "results" / alternate / "linprobe" / cell / "config.json")
                for baseline in (cfg, alternate_cfg):
                    if splits != {k: info["sha256"] for k, info in baseline["manifests"].items()}:
                        raise ValueError(f"Split hashes differ between tokenizers for {arm}/{cell}")
                if not audit:
                    if resolved["input_checkpoint"]["sha256"] != freeze["model_sha256"]:
                        raise ValueError("Backbone changed after freeze")
                    runner.execute(opts, task, percent, seed)
                count += 1
        print(f"{args.action} {arm} finished {percent}% ({count} probes so far)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "probe"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, help="default: <run-root>/eval")
    parser.add_argument("--phase2-root", type=Path, default=BASE / "phase2")
    parser.add_argument("--reference-repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--percentages", nargs="+", type=int, choices=PCTS, default=PCTS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.action == "probe" and not args.arm or args.workers < 0:
        parser.error("probe requires --arm and workers must be nonnegative")
    repo, shared = args.reference_repo.resolve(strict=True), args.phase2_root.resolve(strict=True)
    source_revision = bundled_commit(repo)
    runner = runner_from(repo)
    for arm in ([args.arm] if args.arm else ARMS):
        replay(args, arm, runner, repo, shared, (args.output or args.run_root / "eval").resolve(), source_revision)


if __name__ == "__main__":
    main()
