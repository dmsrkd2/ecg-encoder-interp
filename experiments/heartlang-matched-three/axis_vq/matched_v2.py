"""Train the original A0′ v2 VQ teacher and masked backbone on the same MIMIC train records."""
import argparse
import csv
import fcntl
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reference/a0prime_v2"
DATA = Path(os.environ.get("HEARTLANG_DATA", ROOT / "data" / "heartlang-reproduction")).resolve()
TRAIN_SHA = "7d08440b53a3559775bd8ce19a99e7f22f4ecc37c33c5e17f16992d604b96415"
COMMIT = "70a732c573ecbfc8e5f9caca6a02c6ad1738ecd2"
HISTORICAL = {"teacher": ("full_A0prime_v2_none/vqhbr", "run_vqhbr_training"),
              "backbone": ("full_A0prime_v2_own/pretrain", "run_heartlang_pretraining")}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def worker(config_file):
    """Use the historical epoch loops, changing only checkpoint retention and stopping epoch."""
    import torch

    cfg = read(config_file)
    sys.path.insert(0, cfg["reference_repo"])
    entry = importlib.import_module(HISTORICAL[cfg["stage"]][1])
    sys.argv = [entry.__file__, *cfg["argv"]]
    opts = entry.get_args()
    opts.matched_config_sha256 = sha(config_file)
    out = config_file.parent
    checkpoint = out / "checkpoint.pth"
    original_load = entry.utils.auto_load_model

    def resume(*args, **kwargs):
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state["args"].matched_config_sha256 != opts.matched_config_sha256:
                raise ValueError("Checkpoint belongs to a different matched run")
            rng = state["rng"]
            del state
        original_load(*args, **kwargs)
        if checkpoint.is_file():
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["cpu"])
            torch.cuda.set_rng_state(rng["cuda"])

    def save(*, args, epoch, model, model_without_ddp, optimizer, loss_scaler, save_ckpt_freq):
        state = dict(model=model_without_ddp.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     args=args, scaler=loss_scaler.state_dict(),
                     rng=dict(python=random.getstate(), numpy=np.random.get_state(),
                              cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()))
        tmp = checkpoint.with_suffix(".pth.tmp")
        torch.save(state, tmp)
        tmp.replace(checkpoint)
        write_json(out / "progress.json", {"epoch": epoch, "epochs": cfg["epochs"],
                                          "scheduled_updates": epoch * (cfg["records"] // 512)})

    # The historical driver iterates epochs with range and uses args.epochs to
    # build the cosine schedule. Give just this driver its bounded epoch iterator.
    # Neither math/scheduler calls nor train_one_epoch use this module global.
    def epochs(start, stop):
        if stop != opts.epochs + 1:
            raise ValueError("Unexpected historical epoch range")
        return range(start, min(stop, cfg["epochs"] + 1))

    entry.utils.auto_load_model = resume
    entry.utils.save_model = save
    entry.range = epochs
    entry.main(opts)


def manifest_info(path, cache):
    # Validate both global IDs and cache addresses before using either phase.
    result = hashlib.sha256()
    import pandas as pd
    table = pd.read_csv(path, dtype={"record_id": str})
    if (table.empty or table.record_id.duplicated().any() or table.manifest_index.duplicated().any()
            or not np.array_equal(table.source_row, table.cache_row)
            or not table.batch.is_monotonic_increasing):
        raise ValueError("Invalid matched train manifest")
    for shard, group in table.groupby("batch", sort=False):
        folder = cache / f"batch_{shard}"
        rows = group.source_row.to_numpy()
        ids = np.load(folder / "train_record_ids.npy", mmap_mode="r", allow_pickle=False)
        indices = np.load(folder / "train_record_indices.npy", mmap_mode="r", allow_pickle=False)
        if (read(folder / "cache_summary.json")["variant"] != "A0prime_v2"
                or not np.array_equal(ids[rows].astype(str), group.record_id)
                or not np.array_equal(indices[rows], group.manifest_index)):
            raise ValueError(f"Manifest and v2 train cache identities differ in {folder}")
        result.update(("\n".join(group.record_id) + "\n").encode())
    return len(table), result.hexdigest()


def prepare(args, root, out):
    reference = args.reference_repo.resolve(strict=True)
    from reference.verify import bundled_commit
    snapshot = bundled_commit(reference)
    commit = snapshot or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=reference, text=True).strip()
    if commit != COMMIT:
        raise ValueError("Use the historical HeartLang checkout at " + COMMIT)
    if snapshot is None and subprocess.check_output(
            ["git", "diff", "HEAD", "--name-only", "--", "*.py"], cwd=reference).strip():
        raise ValueError("Historical Python training sources differ from the reference commit")
    historical, entry = HISTORICAL[args.stage]
    phase2 = args.phase2_root.resolve(strict=True)
    source = phase2 / "results" / historical / "config.json"
    if not source.is_file():
        source = ROOT / "configs" / f"vq_{args.stage}.json"
    prior = read(source)
    cache = phase2 / "caches/full/MIMIC-IV_QRS_A0prime_v2"
    full = phase2 / "manifests/mimic/full_train.csv"
    if sha(full) != TRAIN_SHA:
        raise ValueError("Expected the historical full_train.csv")
    manifest = full
    if args.smoke:
        manifest = root / "smoke_train.csv"
        with full.open("rb") as stream:
            content = b"".join(next(stream) for _ in range(513))
        if manifest.exists() and manifest.read_bytes() != content:
            raise ValueError("Unexpected previous smoke manifest")
        if not manifest.exists():
            tmp = manifest.with_suffix(".csv.tmp")
            tmp.write_bytes(content)
            tmp.replace(manifest)
    records, ids_sha = manifest_info(manifest, cache)
    if records != (512 if args.smoke else 720031):
        raise ValueError(f"Unexpected training record count {records}")
    entry_index, = (i for i, value in enumerate(prior["argv"]) if Path(value).name == f"{entry}.py")
    argv = prior["argv"][entry_index + 1:]

    def option(name, value):
        argv[argv.index("--" + name) + 1] = str(value)

    option("qrs_root", cache)
    option("train_manifest", manifest)
    option("output_dir", out)
    option("log_dir", out / "tensorboard")
    teacher = args.stage == "teacher"
    epochs = 1 if args.smoke else (100 if teacher else 30)
    schedule = prior["epochs"]
    if (prior["git_commit"] != COMMIT or prior["effective_batch"] != 512 or prior["microbatch"] != 64
            or prior["accumulation"] != 8 or prior["variant"] != "A0prime_v2" or prior["seed"] != 0):
        raise ValueError("Historical architecture, optimizer or batch configuration differs")
    if args.smoke:
        # One optimizer update of the production architecture and effective batch,
        # at a nonzero LR. Kept separate from every production receipt/checkpoint.
        option("warmup_epochs", 0)
    upstream = None
    if teacher:
        if prior["recon_mask"] != "own" or prior["input_mask"] != "none":
            raise ValueError("Historical teacher must reconstruct its own interval using the full input")
        option("vq_train_split", "train")
    else:
        teacher_dir = root / "teacher"
        receipt = read(teacher_dir / "complete.json")
        upstream = sha(teacher_dir / "checkpoint.pth")
        if (receipt["checkpoint_sha256"] != upstream or receipt["config_sha256"] != sha(teacher_dir / "config.json")
                or receipt["ordered_study_ids_sha256"] != ids_sha or receipt["records"] != records
                or receipt["stage"] != "teacher" or receipt["epoch"] != (1 if args.smoke else 100)
                or prior["input_mask"] != "own"):
            raise ValueError("Incompatible matched teacher")
        option("tokenizer_weight", teacher_dir / "checkpoint.pth")
        option("leakage_output", out / "leakage.json")
    return dict(stage=args.stage, budget="smoke" if args.smoke else "full", variant="A0prime_v2",
                input_mask="none" if teacher else "own", recon_mask="own" if teacher else None,
                records=records, manifest=str(manifest), manifest_sha256=sha(manifest),
                ordered_study_ids_sha256=ids_sha, full_train_sha256=TRAIN_SHA, cache=str(cache),
                epochs=epochs, schedule_epochs=schedule, seed=0, microbatch=64, effective_batch=512,
                accumulation=8, upstream_teacher_sha256=upstream, argv=argv,
                reference_repo=str(reference), git_commit=commit, source_config_sha256=sha(source),
                controller_sha256=sha(Path(__file__)))


def execute(args):
    import torch

    root = args.run.resolve() / ("standalone-v2-smoke" if args.smoke else "standalone-v2")
    out = root / args.stage
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stage.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = prepare(args, root, out)
        path, done, checkpoint = [out / name for name in ("config.json", "complete.json", "checkpoint.pth")]
        if path.exists() and read(path) != cfg:
            raise ValueError(f"An incompatible run owns {out}")
        if not path.exists():
            if checkpoint.exists() or done.exists():
                raise ValueError("Missing provenance for a prior run")
            write_json(path, cfg)
        expected = {key: cfg[key] for key in ("stage", "budget", "records", "manifest_sha256",
                                               "ordered_study_ids_sha256", "upstream_teacher_sha256")}
        expected.update(config_sha256=sha(path), epoch=cfg["epochs"])
        if done.exists():
            if read(done) != dict(**expected, checkpoint_sha256=sha(checkpoint)):
                raise ValueError("Completion receipt mismatch")
            return
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
               str(Path(__file__).resolve()), "--worker-config", str(path)]
        with (out / "console.log").open("a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state["epoch"] != cfg["epochs"] or state["args"].matched_config_sha256 != sha(path)
                or state["args"].tokenizer_variant != cfg["variant"] or not state["optimizer"]["state"]
                or not state["model"] or "rng" not in state):
            raise ValueError("Incomplete training checkpoint")
        del state
        write_json(done, dict(**expected, checkpoint_sha256=sha(checkpoint)))
        print(done, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--stage", choices=HISTORICAL)
    parser.add_argument("--phase2-root", type=Path, default=DATA / "phase2")
    parser.add_argument("--reference-repo", type=Path, default=SOURCE)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_config:
        worker(args.worker_config)
    elif args.run and args.stage:
        execute(args)
    else:
        parser.error("Supply --run and --stage")
