"""Launch the paired HeartLang GPU experiments and record exactly which inputs they used."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    "cpsc2018": ("CPSC2018", "data", "CPSC2018", 9),
    "csn": ("CSN", "data", "CSN", 38),
    "ptb_super": ("PTBXL", "superdiagnostic", "superdiagnostic", 5),
    "ptb_sub": ("PTBXL", "subdiagnostic", "subdiagnostic", 23),
    "ptb_form": ("PTBXL", "form", "form", 19),
    "ptb_rhythm": ("PTBXL", "rhythm", "rhythm", 12),
}
DEFAULT_ROOT = Path("/path/to/workspace/heartlang-reproduction/phase2")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    Path(f.name).replace(path)


@contextmanager
def stage_lock(folder):
    import fcntl
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def batch_geometry(target, maximum_gpus, micro, available):
    # Reproduce the original LP small-subset cap before dividing over devices.
    while target > available and target > 1:
        target //= 2
    if available < 1:
        raise ValueError("Empty training split")
    world = min(target, max(1, maximum_gpus))
    while target % world:
        world -= 1
    local = min(micro, target // world)
    while target % (world * local):
        local -= 1
    return dict(effective_batch=target, world=world, microbatch=local, accumulation=target // (world*local))


def gpu_names(device_count):
    if not device_count:
        return []
    import torch
    if torch.cuda.device_count() < device_count:
        raise ValueError(f"Requested {device_count} GPUs, visible: {torch.cuda.device_count()}")
    return [torch.cuda.get_device_name(i) for i in range(device_count)]


def options(**values):
    result = []
    for name, value in values.items():
        if value is not None:
            result += ["--" + name, str(value)]
    return result


def mode(a):
    if a.replay_backbone:
        return "replay"
    if getattr(a, "pretrain_epoch", None) is not None:
        return f"{a.budget}_ep{a.pretrain_epoch}"
    return "smoke" if a.smoke else a.budget


def run_id(a, stage):
    mask = "none" if stage == "vqhbr" else a.input_mask
    return f"{mode(a)}_{a.variant}_{mask}"


def epochs(a, stage):
    if a.smoke:
        return (2 if stage == "linprobe" else 1), 0
    if stage == "linprobe":
        return 100, 10
    full = a.budget == "full"
    if stage == "vqhbr":
        return (100, 10) if full else (20, 2)
    return (200, 5) if full else (40, 1)


def expected_checkpoint(a, stage):
    if stage == "pretrain" and getattr(a, "pretrain_epoch", None) is not None:
        source_run = f"{a.budget}_{a.variant}_{a.input_mask}"
        return a.root / "checkpoints" / source_run / stage / f"checkpoint-{a.pretrain_epoch}.pth"
    return a.root / "checkpoints" / run_id(a, stage) / stage / f"checkpoint-{epochs(a, stage)[0]}.pth"


def prepare(a, task=None, pct=None, seed=0):
    stage = a.stage
    scope = "smoke" if a.smoke else a.budget
    if getattr(a, "pretrain_epoch", None) is not None:
        scope = mode(a)
    name = run_id(a, stage)
    part = Path(stage) if not task else Path(stage, task, str(pct), f"seed_{seed}")
    ckpt = a.root/"checkpoints"/name/part
    result = a.root/"results"/name/part
    n_epoch, warmup = epochs(a, stage)
    suffix = "" if a.variant == "A0" else "_A0prime_v2"
    manifest_root = a.root/"manifests"
    upstream = None
    pred = None
    if stage in ("vqhbr", "pretrain"):
        split = "val" if stage == "vqhbr" else "train"
        manifest = manifest_root/"mimic"/f"{scope}_{split}.csv"
        ids = {"train_records": manifest}
        with manifest.open("rb") as f:
            count = sum(1 for _ in f) - 1
        cache = a.root/"caches"/("smoke" if a.smoke else "full")/("MIMIC-IV_QRS"+suffix)
        target = (25 if stage == "vqhbr" else 50) if a.smoke else 512
        batch = batch_geometry(target, a.gpus, a.micro or (25 if a.smoke else 64), count)
        args = options(qrs_root=cache, train_manifest=manifest, manifest_row="cache_row" if a.smoke else "source_row",
                       gradient_accumulation_steps=batch["accumulation"])
        if stage == "vqhbr":
            entry = "run_vqhbr_training.py"
            args += options(model="vqhbr", vq_train_split="val", codebook_n_emd=8192, codebook_emd_dim=128,
                            opt="adamw", weight_decay=1e-4, peak_lr=5e-5, min_lr=1e-5,
                            recon_mask="none" if a.variant=="A0" else "own")
            args += ["--quantize_kmeans_init", "--disable_eval", "--opt_betas", "0.9", "0.99"]
        else:
            entry = "run_heartlang_pretraining.py"
            upstream = expected_checkpoint(a, "vqhbr")
            args += options(model="HeartLang", tokenizer_model="vqhbr", tokenizer_weight=upstream,
                            lr=5e-4, min_lr=1e-5, clip_grad=3.0, layer_scale_init_value=.1,
                            opt="adamw", opt_eps=1e-8, weight_decay=.05, codebook_size=8192,
                            codebook_dim=128, input_mask=a.input_mask if a.variant!="A0" else None, leakage_batches=3,
                            leakage_output=result/"leakage.json")
            args += ["--opt_betas", "0.9", "0.98"]
    else:
        entry = "run_class_finetuning.py"
        dataset, subdir, id_dir, classes = TASKS[task]
        cache = a.root/"caches"/(dataset+"_QRS"+suffix)/subdir
        idx = manifest_root/"lp"/id_dir/f"train_{pct}pct_indices.npy"
        train_ids = idx.with_name(f"train_{pct}pct_ids.npy")
        ids = {"train_subset_ids": train_ids, "train_indices": idx}
        ids.update({split: cache/f"{split}_record_ids.npy" for split in ("train","val","test")})
        rows = np.load(idx, allow_pickle=False)
        if not np.array_equal(np.load(ids["train"], allow_pickle=False)[rows].astype(str),
                              np.load(train_ids, allow_pickle=False).astype(str)):
            raise ValueError(f"Fixed subset IDs differ from the cache: {task}/{pct}")
        count = len(rows)
        batch = batch_geometry(64 if a.smoke else 256, a.gpus, a.micro or (16 if a.smoke else 256), count)
        upstream = a.replay_backbone or expected_checkpoint(a, "pretrain")
        pred = a.root/"results"/name/"predictions"/task/str(pct)/f"seed_{seed}"/"linear.npz"
        args = options(dataset_dir=cache, train_indices=idx, model="HeartLang_finetune_base",
                       finetune=upstream, predictions=pred, trainable="linear", split_ratio=pct/100,
                       sampling_method="random", lr=.005, min_lr=1e-5, opt="adamw",
                       layer_decay=.9, weight_decay=.05, input_mask=a.input_mask if a.variant!="A0" else None,
                       nb_classes=classes, update_freq=batch["accumulation"])
        args.append("--is_binary")
    args += options(output_dir=ckpt, log_dir=result/"tensorboard", epochs=n_epoch, warmup_epochs=warmup,
                    save_ckpt_freq=min(n_epoch, 10) if stage!="linprobe" else n_epoch,
                    batch_size=batch["microbatch"], num_workers=a.workers, tokenizer_variant=a.variant,
                    world_size=batch["world"], seed=seed, device="cuda" if a.gpus else "cpu")
    if a.smoke and not a.gpus:
        args.append("--smoke_tiny")
    cmd = [sys.executable]
    if a.gpus:
        cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={batch['world']}"]
    cmd += [str(ROOT/entry), *args]
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    config = dict(run=name, stage=stage, budget=scope, smoke=a.smoke, variant=a.variant,
                  input_mask="none" if stage=="vqhbr" else a.input_mask,
                  recon_mask=("none" if a.variant=="A0" else "own") if stage=="vqhbr" else None,
                  task=task, percent=pct, seed=seed, epochs=n_epoch, warmup_epochs=warmup, count=count,
                  requested_gpus=a.gpus, gpu_names=gpu_names(batch["world"]) if a.gpus else [], device="cuda" if a.gpus else "cpu", **batch,
                  cache=str(cache), git_commit=commit, argv=cmd,
                  visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES","all"),
                  manifests={k:{"path":str(path),"sha256":sha(path)} for k,path in ids.items()})
    config["tokenizer_config"] = {"path": str(ROOT/"configs/a0prime.yaml"),
                                  "sha256": sha(ROOT/"configs/a0prime.yaml"),
                                  "yaml": (ROOT/"configs/a0prime.yaml").read_text()}
    if upstream is not None:
        if not upstream.is_file():
            raise FileNotFoundError(f"Missing {stage} dependency: {upstream}")
        config["input_checkpoint"] = {"path":str(upstream),"sha256":cached_sha(upstream)}
        if getattr(a, "pretrain_epoch", None) is not None:
            config["pretrain_source"] = probe_source(upstream, a)
    outputs = {"checkpoint":ckpt/f"checkpoint-{n_epoch}.pth"}
    if pred:
        outputs.update(best=ckpt/"checkpoint-best.pth", predictions=pred)
    if stage=="pretrain" and a.variant!="A0": outputs["leakage"]=result/"leakage.json"
    return cmd, config, result, outputs


# LP reuses one read-only pretraining checkpoint across many tasks in this process.
DIGESTS = {}
PROBE_SOURCES = {}
def cached_sha(path):
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in DIGESTS:
        DIGESTS[key] = sha(path)
    return DIGESTS[key]


def probe_source(path, a):
    """Verify that an intermediate checkpoint belongs to the requested full arm."""
    import torch
    config_path = a.root / "results" / f"{a.budget}_{a.variant}_{a.input_mask}" / "pretrain" / "config.json"
    config = json.loads(config_path.read_text())
    expected = (a.variant, a.input_mask, "pretrain", "full")
    if tuple(config[k] for k in ("variant", "input_mask", "stage", "budget")) != expected:
        raise ValueError("Intermediate checkpoint's training configuration belongs to another arm")
    if not 0 < a.pretrain_epoch < config["epochs"]:
        raise ValueError("Intermediate epoch must precede the full pretraining schedule's end")
    key = (cached_sha(path), sha(config_path), a.pretrain_epoch, a.variant, a.input_mask)
    if key not in PROBE_SOURCES:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        args = checkpoint["args"]
        if (checkpoint["epoch"], args.tokenizer_variant, args.input_mask) != (a.pretrain_epoch, a.variant, a.input_mask):
            raise ValueError("Checkpoint epoch, tokenizer variant or input mask disagrees with the requested probe")
        PROBE_SOURCES[key] = dict(epoch=checkpoint["epoch"], schedule_epochs=config["epochs"],
                                  git_commit=config["git_commit"], config_path=str(config_path),
                                  config_sha256=key[1], manifests=config["manifests"])
    return PROBE_SOURCES[key]


def signature(cfg):
    # Allow relocation, but require equivalent hyperparameters, selected IDs, source,
    # device count, trained upstream weights and architecture.
    skip = {"--output_dir","--log_dir","--qrs_root","--train_manifest","--tokenizer_weight",
            "--dataset_dir","--train_indices","--finetune","--predictions","--leakage_output"}
    argv = cfg["argv"][cfg["argv"].index(next(x for x in cfg["argv"] if x.endswith(".py")))+1:]
    params = [value for i,value in enumerate(argv) if value not in skip and (i==0 or argv[i-1] not in skip)]
    return dict(commit=cfg["git_commit"], run=cfg["run"], stage=cfg["stage"], task=cfg["task"],
                params=params, world=cfg["world"], tokenizer_yaml=cfg.get("tokenizer_config",{}).get("sha256"), data={k:v["sha256"] for k,v in cfg["manifests"].items()},
                upstream=cfg.get("input_checkpoint",{}).get("sha256"))


def verify_pair_settings(root, cfg):
    # Use one contract across variants, including the small-subset batch cap.
    if cfg["run"].startswith("replay_"):
        return
    scope = cfg["budget"]
    task = cfg["task"] or "mimic"
    folder = root/"results"/f"{scope}_comparison"/"paired_settings"/cfg["stage"]/task/str(cfg["percent"])
    keys = ("stage","git_commit","count","seed","world","microbatch","accumulation","effective_batch","epochs","warmup_epochs","device")
    shared = {k: cfg[k] for k in keys}
    shared["record_hashes"] = {k:v["sha256"] for k,v in cfg["manifests"].items()}
    if "pretrain_source" in cfg:
        source = cfg["pretrain_source"]
        shared["pretrain_source"] = {k:source[k] for k in ("epoch", "schedule_epochs", "git_commit")}
        shared["pretrain_source"]["record_hashes"] = {k:v["sha256"] for k,v in source["manifests"].items()}
    path = folder/f'seed_{cfg["seed"]}.json'
    with stage_lock(folder):
        if path.exists() and json.loads(path.read_text()) != shared:
            raise ValueError(f"Paired runs must use the same selection, device count and schedule: {path}")
        if not path.exists():
            atomic_json(path, shared)


def execute(a, task=None, pct=None, seed=0):
    cmd,cfg,result,outputs = prepare(a,task,pct,seed)
    if a.plan:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
        return
    verify_pair_settings(a.root, cfg)
    with stage_lock(result):
        receipt=result/"complete.json"
        config_file=result/"config.json"
        key=signature(cfg)
        if config_file.exists() and signature(json.loads(config_file.read_text()))!=key:
            raise ValueError(f"Existing run has different code, selection, or settings: {result}")
        if receipt.exists():
            saved=json.loads(receipt.read_text())
            if not all(path.is_file() and cached_sha(path)==saved["outputs"][k]["sha256"] for k,path in outputs.items()):
                raise ValueError(f"Completed outputs differ at {result}")
            print(f"Using completed {result}", flush=True)
            return
        atomic_json(config_file, cfg)
        if a.reuse_from:
            old=json.loads((a.reuse_from/"config.json").read_text())
            proof=json.loads((a.reuse_from/"complete.json").read_text())
            if key!=signature(old) or set(outputs)!=set(proof["outputs"]):
                raise ValueError("Checkpoint provenance differs in commit, data, training settings or GPU count")
            for k,path in outputs.items():
                desc=proof["outputs"][k]
                source=Path(desc["path"]).resolve(strict=True)
                if sha(source)!=desc["sha256"]: raise ValueError(f"Checkpoint checksum changed: {source}")
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists(): path.symlink_to(source)
                if path.resolve()!=source: raise ValueError(f"Existing file at {path}")
            elapsed=0.
        else:
            start=time.monotonic()
            for path in outputs.values(): path.parent.mkdir(parents=True,exist_ok=True)
            env=dict(os.environ, PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
            for key_name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
                env.setdefault(key_name,"1")
            print(f"Starting {cfg['run']}/{result.name}: {cfg['world']} × {cfg['microbatch']} × {cfg['accumulation']}",flush=True)
            with (result/"console.log").open("ab") as log:
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            elapsed=time.monotonic()-start
        atomic_json(receipt,dict(wall_seconds=elapsed, config_sha256=sha(config_file),
                    reused_from=str(a.reuse_from) if a.reuse_from else None,
                    outputs={k:{"path":str(path), "sha256":sha(path)} for k,path in outputs.items()}))
        print(f"Completed {result} ({elapsed:.1f} s)",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["vqhbr","pretrain","linprobe"])
    p.add_argument("--variant","--tokenizer_variant",choices=["A0","A0prime_v2"],required=True)
    p.add_argument("--input-mask","--input_mask",choices=["none","own"],default="none")
    p.add_argument("--budget",choices=["screening","full"],required=True)
    p.add_argument("--smoke",action="store_true",help="500 fixed MIMIC rows and two LP epochs")
    p.add_argument("--artifact-root", type=Path, dest="root", default=os.environ.get("HEARTLANG_ARTIFACT_ROOT",DEFAULT_ROOT))
    p.add_argument("--gpus",type=int,default=1,help="Local CUDA devices to use (0 for CPU)")
    p.add_argument("--micro-batch",type=int,dest="micro",help="Maximum examples per device per forward pass")
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--tasks",nargs="+",choices=TASKS)
    p.add_argument("--percentages",nargs="+",type=int,choices=[1,10,100])
    p.add_argument("--seeds",nargs="+",type=int,choices=[0,1,2],default=[0,1,2])
    p.add_argument("--reuse-from",type=Path,help="Verified full A0 stage directory containing config.json and complete.json")
    p.add_argument("--replay-backbone",type=Path,help="Run a separate A0 linear-probe replay of this historical checkpoint")
    p.add_argument("--pretrain-epoch", type=int, help="Probe an intermediate full checkpoint in separate full_epN output folders")
    p.add_argument("--plan",action="store_true",help="Print resolved config after validating files")
    a=p.parse_args()
    a.root=Path(a.root).expanduser().resolve()
    if a.pretrain_epoch is not None and (a.stage!="linprobe" or a.budget!="full" or a.smoke or a.replay_backbone or a.reuse_from or not 0<a.pretrain_epoch<200):
        p.error("--pretrain-epoch requires full linear probing, an epoch from 1 to 199, and no smoke/replay/reuse options")
    if a.variant=="A0" and a.input_mask!="none": p.error("A0 supports only unmasked backbone input")
    if a.gpus<0 or a.workers<0 or (a.micro is not None and a.micro<1): p.error("Invalid number of GPUs/workers or microbatch")
    if a.reuse_from and (a.budget!="full" or a.smoke or a.variant!="A0" or a.stage=="linprobe"):
        p.error("--reuse-from applies to full A0 VQ or pretraining stages")
    if a.replay_backbone:
        if a.variant!="A0" or a.stage!="linprobe" or a.budget!="full" or a.smoke:
            p.error("--replay-backbone requires a full A0 linear probe")
        a.replay_backbone=a.replay_backbone.resolve(strict=True)
    if a.stage=="linprobe":
        for task in a.tasks or (["ptb_super"] if a.smoke else TASKS):
            for pct in a.percentages or ([1] if a.smoke else [1,10,100]):
                for seed in a.seeds:
                    execute(a,task,pct,seed)
    else:
        execute(a)


if __name__=="__main__":
    main()
