"""Run original-A0 linear probes on a frozen continuous-axis student and score it.

Accepts either the historical Rel lock/check pair or the fixed eight-axis
profile. Both paths freeze an epoch-30 A0 student before any PTB data access.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from axis_vq.continuous_gates import SHARED


TASKS = ("ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm")
PCTS = (100, 10, 1)
SEEDS = (0, 1, 2)
A0_REPLAY = "replay_A0_none"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(value, out, indent=2, allow_nan=False)
            out.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def rel_proof(args, ck):
    if not args.locked or not args.check_report:
        raise ValueError("The historical Rel model requires --locked and --check-report")
    check = json.loads(args.check_report.read_text())
    lock = json.loads(args.locked.read_text())
    lock_hash = sha(args.locked)
    if (check.get("stage") != "check" or not check.get("mandatory_pass")
            or check.get("locked_file_sha256") != lock_hash
            or check.get("gate_report_sha256") != lock.get("gate_report_sha256")
            or check.get("selected_shared") != lock.get("selected_shared")):
        raise ValueError("Cannot evaluate PTB before a passing MIMIC Rel check bound to the locked axes")
    provenance = ck.get("provenance") or {}
    bound = ck.get("locked_file_sha256", provenance.get("locked_file_sha256"))
    if bound != lock_hash:
        raise ValueError("Expected student export bound to locked_file_sha256")
    return {"locked_file_sha256": lock_hash, "check_report_sha256": sha(args.check_report),
            "selected_shared": lock["selected_shared"], "rel": True}


def fixed_profile_proof(args, ck, model_hash):
    if args.locked or args.check_report:
        raise ValueError("Use --axes-profile alone for the fixed eight-axis model")
    profile = json.loads(args.axes_profile.read_text())
    profile_hash = sha(args.axes_profile)
    names = list(SHARED)
    if (profile.get("profile") != "A0_shared8_without_rel" or profile.get("shared_axes") != names
            or profile.get("include_rel", False) is not False):
        raise ValueError("Expected the fixed ordered eight shared axes on A0 with Rel omitted")

    identity = ck.get("identity", {})
    config = identity.get("axis_config", {})
    if (ck.get("axes_profile_sha256") != profile_hash or identity.get("axes_profile_sha256") != profile_hash
            or identity.get("gate_hashes", {}).get("axes_profile") != profile_hash
            or identity.get("protocol_sha256") != profile.get("protocol_sha256")
            or config.get("shared_axes") != names or config.get("include_rel") is not False):
        raise ValueError("Profile, protocol or axis configuration differs from the trained model")
    scalers = profile.get("scaling", {}).get("shared", {})
    if set(scalers) != set(names):
        raise ValueError("Missing or unexpected shared-axis scalers")
    for field, plural in (("center", "centers"), ("scale", "scales")):
        v = [scalers[k][field] for k in names]
        if config.get(plural) != v or not np.isfinite(v).all() or (field == "scale" and min(v) <= 0):
            raise ValueError("Fit scalers differ from the frozen profile or are invalid")
    required_hashes = ("teacher_sha256", "manifest_sha256", "used_studies_sha256", "protocol_sha256")
    sources = identity.get("source_sha256", {})
    if (not {"axis_vq/continuous_train.py", "axis_vq/continuous_teacher.py", "modeling_pretrain.py"} <= sources.keys()
            or not re.fullmatch(r"[0-9a-f]{40}", str(identity.get("git")))
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in
                   [*(identity.get(k) for k in required_hashes), *sources.values()])):
        raise ValueError("Incomplete production model provenance")
    if (identity.get("stage") != "backbone" or identity.get("budget") != "full"
            or identity.get("provisional") is not False or identity.get("epochs") != 30
            or identity.get("effective_batch") != 512 or identity.get("seed") != 0):
        raise ValueError("Expected a full, completed epoch-30 production backbone")
    profile_dir = args.axes_profile.resolve(strict=True).parent
    manifests_file = profile_dir / "manifests.json"
    manifests = json.loads(manifests_file.read_text())
    if (manifests.get("profile") != "A0"
            or sha(profile_dir / "protocol.json") != profile["protocol_sha256"]
            or manifests.get("protocol_sha256") != profile["protocol_sha256"]
            or manifests["hashes"]["fit"] != profile.get("fit_manifest_sha256")
            or sha(profile_dir / "fit.csv") != manifests["hashes"]["fit"]
            or not re.fullmatch(r"[0-9a-f]{64}", str(profile.get("fit_measurements_sha256")))
            or profile.get("fit_records") != 16000 or manifests["counts"]["fit"]["records"] != 16000
            or manifests["counts"]["teacher"]["records"] != 80004
            or manifests["counts"]["backbone"]["records"] != identity.get("records")
            or manifests["hashes"]["backbone"] != identity["manifest_sha256"]
            or sha(profile_dir / "backbone.csv") != identity["manifest_sha256"]):
        raise ValueError("Training lineage differs from the MIMIC A0 protocol, scaling fit or backbone manifest")
    updates = identity.get("records", 0) // 512 * 30
    if not updates or ck.get("step") != updates or identity.get("total_updates") != updates:
        raise ValueError("Checkpoint has not completed the full declared training budget")
    parent = args.checkpoint.resolve(strict=True).parent
    config_file, receipt_file = parent / "config.json", parent / "complete.json"
    receipt = json.loads(receipt_file.read_text())
    if (json.loads(config_file.read_text()).get("identity") != identity
            or receipt.get("stage") != "backbone" or receipt.get("budget") != "full"
            or receipt.get("provisional") is not False or receipt.get("updates") != updates
            or receipt.get("axes_profile_sha256") != profile_hash
            or receipt.get("checkpoint_sha256") != model_hash):
        raise ValueError("Checkpoint does not match the completed backbone run")
    return {"selected_shared": names, "rel": False, "axes_profile_sha256": profile_hash,
            "training_commit": identity["git"], "source_sha256": sources,
            "training_manifests_sha256": sha(manifests_file),
            "fit_measurements_sha256": profile["fit_measurements_sha256"],
            "training_config_sha256": sha(config_file), "training_receipt_sha256": sha(receipt_file),
            **{k: identity[k] for k in required_hashes}}


def frozen_inputs(args):
    """Read only MIMIC-derived artifacts until the trained model is immutable."""
    import torch
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ck.get("epoch") != 30:
        raise ValueError("Expected a completed epoch-30 student")
    model_hash = sha(args.checkpoint)
    fixed = getattr(args, "axes_profile", None) is not None
    proof = fixed_profile_proof(args, ck, model_hash) if fixed else rel_proof(args, ck)
    if not isinstance(ck.get("model"), dict):
        raise ValueError("Student checkpoint must export the HeartLang backbone under 'model'")
    stripped = {name.removeprefix("backbone."): value for name, value in ck["model"].items()}
    if "cls_token" not in stripped or stripped["cls_token"].shape[-1] != 768:
        raise ValueError("Expected the full-size production HeartLang student rather than the teacher or a smoke model")
    enc = {k.split('.')[2] for k in stripped if k.startswith("transformer.layers.")}
    if enc != {str(i) for i in range(12)}:
        raise ValueError("Expected all 12 standard transformer layers in the replay export")
    if fixed and (getattr(stripped.get("lm_head.weight"), "shape", None) != (len(SHARED), 768)
                  or getattr(stripped.get("lm_head.bias"), "shape", None) != (len(SHARED),)):
        raise ValueError("Expected exactly eight student output coordinates")
    settings = ck.get("args")
    for key, expected in (("tokenizer_variant", "A0"), ("input_mask", "none")):
        actual = settings.get(key,expected) if isinstance(settings,dict) else getattr(settings,key,expected)
        if actual not in (expected, None) or actual is None and key=="tokenizer_variant":
            raise ValueError(f"Checkpoint is incompatible with A0 input: {key}={actual}")
    return {"variant": "A0", "input_mask": "none", "stage": "frozen_student",
            "model_sha256": model_hash, "epoch": ck["epoch"], **proof,
            "seeds": list(SEEDS), "tasks": list(TASKS), "percentages": list(PCTS),
            "train_folds": list(range(1,9)), "validation_fold": 9, "test_fold": 10}


def probe(args):
    proof = frozen_inputs(args)
    repo, shared = args.reference_repo.resolve(strict=True), args.phase2_root.resolve(strict=True)
    output = args.output.resolve()
    if output == shared or output in shared.parents:
        raise ValueError("Pass a dedicated new output directory")
    script = repo/"scripts/a0prime/experiment.py"
    proof.update(reference_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                 replay_runner_sha256=sha(script), finetune_runner_sha256=sha(repo/"run_class_finetuning.py"),
                 shared_root=str(shared))
    output.mkdir(parents=True,exist_ok=True)
    work = output/"artifacts"
    with (output/".init.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        freeze = output/"ptb_freeze.json"
        if freeze.is_file():
            if json.loads(freeze.read_text()) != proof:
                raise ValueError("Existing PTB output belongs to another model or evaluation protocol")
        elif work.exists():
            raise ValueError("Refusing an existing artifacts directory without its model freeze")
        else:
            atomic_json(freeze,proof)
        work.mkdir(exist_ok=True)
        for key in ("manifests","caches"):
            target=(shared/key).resolve(strict=True)
            dest=work/key
            if not dest.exists():
                dest.symlink_to(target, target_is_directory=True)
            if dest.resolve(strict=True)!=target:
                raise ValueError(f"Unexpected replay input: {dest}")
    cmd = [sys.executable,str(script),"linprobe","--budget","full","--variant","A0","--input-mask","none",
           "--artifact-root",str(work),"--replay-backbone",str(args.checkpoint.resolve(strict=True)),
           "--tasks",*args.tasks,"--percentages",*map(str,args.percentages),"--seeds",*map(str,SEEDS),
           "--gpus",str(args.gpus),"--workers",str(args.workers)]
    if args.micro_batch is not None:
        cmd.extend(["--micro-batch",str(args.micro_batch)])
    print("Running", *cmd, flush=True)
    subprocess.run(cmd,cwd=repo,check=True)


def test_patients(path):
    mapping={}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(row["strat_fold"])!=10:
                continue
            eid, pid = row["ecg_id"],row["patient_id"]
            if not pid.strip() or not eid.strip() or eid in mapping:
                raise ValueError("Missing patient or repeated ECG ID in fold 10 map")
            mapping[eid]=pid
    return mapping


def freeze_receipts(output, task, pct):
    freeze = json.loads((output/"ptb_freeze.json").read_text())
    model_hash = freeze["model_sha256"]
    results = output/"artifacts"/"results"/A0_REPLAY
    for seed in SEEDS:
        run=results/"linprobe"/task/str(pct)/f"seed_{seed}"
        cfg=json.loads((run/"config.json").read_text())
        receipt=json.loads((run/"complete.json").read_text())
        p=results/"predictions"/task/str(pct)/f"seed_{seed}"/"linear.npz"
        if (cfg["run"]!=A0_REPLAY or cfg["task"]!=task or cfg["percent"]!=pct or cfg["seed"]!=seed
                or cfg["input_checkpoint"]["sha256"]!=model_hash or cfg["epochs"]!=100
                or cfg["variant"]!="A0" or cfg["input_mask"]!="none" or receipt.get("reused_from") is not None
                or receipt["config_sha256"]!=sha(run/"config.json") or receipt["outputs"]["predictions"]["sha256"]!=sha(p)):
            raise ValueError(f"Incompatible or incomplete LP receipt at {run}")
        yield p


def assemble_scores(args):
    output = args.output.resolve(strict=True)
    freeze = json.loads((output/"ptb_freeze.json").read_text())
    if freeze.get("stage")!="frozen_student" or freeze["epoch"]!=30 or freeze["tasks"]!=list(TASKS):
        raise ValueError("Expected a frozen production PTB experiment")
    repo=args.reference_repo.resolve(strict=True)
    actual_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    if actual_commit!=freeze["reference_commit"] or sha(repo/"scripts/a0prime/experiment.py")!=freeze["replay_runner_sha256"]:
        raise ValueError("Replay code changed after freeze")
    sys.path.insert(0,str(repo))
    from scripts.a0prime.aggregate import load_npz, checked_pair, auc_by_label, ranks, weighted_auc

    paths={(task,pct):list(freeze_receipts(output,task,pct)) for pct in PCTS for task in TASKS}
    # Never consult PTB metadata or scores until all specified LP runs are complete.
    subjects=test_patients(args.ptb_metadata)
    predsets={}
    rows=[]
    patient_union=set()
    for (task,pct), files in paths.items():
        preds=[load_npz(f) for f in files]
        for entry in preds[1:]:
            checked_pair(preds[0],entry)
        ids, names, labels = preds[0][:3]
        selected=(labels.sum(0)>=10) & (labels.sum(0)<len(labels))
        if not selected.any():
            raise ValueError(f"No eligible labels for {task}")
        pids=[subjects[x] for x in ids]
        patient_union.update(pids)
        proba=np.mean([x[3] for x in preds],axis=0)
        single=[float(auc_by_label(labels,x[3])[selected].mean()) for x in preds]
        auc=float(auc_by_label(labels,proba)[selected].mean())
        row={"task":task,"percent":pct,"records":len(ids),"patients":len(set(pids)),
             "macro_auc_seed_mean_predictions":auc,"seed_macro_aucs":dict(zip(map(str,SEEDS),single)),
             "included":names[selected].tolist(),"excluded":names[~selected].tolist()}
        rows.append(row)
        plans=[ranks(labels[:,j],proba[:,j]) for j in np.flatnonzero(selected)]
        predsets[(task,pct)]=(pids,plans,row)
    all_patients=sorted(patient_union)
    pindex={x:i for i,x in enumerate(all_patients)}
    draw_index={key:np.asarray([pindex[p] for p in pids]) for key,(pids,_,_) in predsets.items()}
    resamples={key:[] for key in predsets}
    rng=np.random.RandomState(0)
    n=len(all_patients)
    for start in range(0,args.bootstrap,32):
        b=min(32,args.bootstrap-start)
        draws=rng.randint(n,size=(b,n))
        patient_weights=np.bincount((draws+np.arange(b)[:,None]*n).ravel(),minlength=b*n).reshape(b,n)
        for key,(_,plans,_) in predsets.items():
            w=patient_weights[:,draw_index[key]]
            resamples[key].extend(np.mean([weighted_auc(w,plan) for plan in plans],axis=0))
    def ci(values):
        good=np.asarray(values,dtype=float)
        good=good[np.isfinite(good)]
        return {"bootstrap_draws":args.bootstrap,"defined_draws":len(good),
                "bootstrap95":np.percentile(good,[2.5,97.5]).tolist() if len(good) else None}
    composites=[]
    for pct in PCTS:
        cols=[]
        point=[]
        for task in TASKS:
            key=task,pct
            predsets[key][2].update(ci(resamples[key]))
            point.append(predsets[key][2]["macro_auc_seed_mean_predictions"])
            cols.append(resamples[key])
        composites.append({"percent":pct,"four_task_mean":float(np.mean(point)),**ci(np.mean(cols,axis=0))})
    result={"stage":"scored","variant":"A0","model_sha256":freeze["model_sha256"],
            "metadata_sha256":sha(args.ptb_metadata),"probe_seeds":list(SEEDS),
            "bootstrap":"Resample the same fold-10 patients across tasks and percentages. Reject draws with missing classes, keep locked label lists.",
            "primary_percent":100,"tasks":rows,"composites":composites}
    atomic_json(output/"ptb_summary.json",result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    p=modes.add_parser("probe")
    for key in ("reference-repo","phase2-root","output","checkpoint"):
        p.add_argument("--"+key,type=Path,required=True)
    profiles = p.add_mutually_exclusive_group(required=True)
    profiles.add_argument("--axes-profile", type=Path, help="Frozen fixed eight-axis, no-Rel profile")
    profiles.add_argument("--locked", type=Path, help="Historical locked shared axes with Rel")
    p.add_argument("--check-report", type=Path, help="Passing check report paired with --locked")
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--percentages",nargs="+",type=int,choices=PCTS,default=list(PCTS))
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--gpus",type=int,default=1)
    p.add_argument("--micro-batch",type=int)
    s=modes.add_parser("score")
    for key in ("reference-repo","output","ptb-metadata"):
        s.add_argument("--"+key,type=Path,required=True)
    s.add_argument("--bootstrap",type=int,default=2000,choices=[2000])
    args=parser.parse_args()
    if args.mode == "probe" and bool(args.locked) != bool(args.check_report):
        p.error("--locked and --check-report must be passed together")
    (probe if args.mode=="probe" else assemble_scores)(args)


if __name__=="__main__":
    main()
