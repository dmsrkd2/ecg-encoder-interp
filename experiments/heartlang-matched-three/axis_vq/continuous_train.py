"""Train the continuous-axis teacher or masked HeartLang student on original A0.

Scope is MIMIC pretraining. A one-update smoke run may exercise provisional
targets; it writes a separate, budget-tagged model that cannot seed a full run.
"""
import argparse
import fcntl
import gzip
import json
import os
import pickle
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from axis_vq.continuous_gates import SHARED
from axis_vq.continuous_teacher import ContinuousAxisTeacher
from axis_vq.production_data import A0ManifestDataset, file_sha256


def read_json(path):
    return json.loads(Path(path).read_text())


def write_atomic(path, value, binary=False):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if binary:
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def axis_configuration(args):
    profile_path = getattr(args, "axes_profile", None)
    if getattr(args, "without_rel", False):
        if not profile_path or args.gates or args.locked or args.check:
            raise ValueError("--without-rel requires only --axes-profile, with no selection gates")
        profile = read_json(profile_path)
        names = profile.get("shared_axes")
        if (profile.get("profile") != "A0_shared8_without_rel" or names != list(SHARED)
                or profile.get("include_rel", False) is not False
                or not re.fullmatch(r"[0-9a-f]{64}", str(profile.get("protocol_sha256", "")))):
            raise ValueError("Expected the fixed, ordered eight shared axes and a protocol SHA256")
        scaling = profile.get("scaling", {}).get("shared", {})
        if set(scaling) != set(names):
            raise ValueError("Require fit scaling for exactly the eight shared axes")
        centers = [scaling[name].get("center") for name in names]
        scales = [scaling[name].get("scale") for name in names]
        if (not all(isinstance(v, (float, int)) and not isinstance(v, bool) and np.isfinite(v)
                    for v in centers + scales) or min(scales) <= 0):
            raise ValueError("Fit centers and scales must be finite and scales positive")
        return (dict(shared_axes=names, centers=centers, scales=scales, include_rel=False),
                dict(axes_profile=file_sha256(profile_path)))
    if profile_path:
        raise ValueError("--axes-profile is for the fixed --without-rel experiment")
    if args.budget == "smoke" and not (args.gates or args.locked or args.check):
        return dict(shared_axes=["qrs_duration"], centers=[100., 1.], scales=[20., .25]), {}
    if not all((args.gates, args.locked, args.check)):
        raise ValueError("Provide select gates, locked subset and check gates together")
    hashes = {k: file_sha256(getattr(args, k)) for k in ("gates", "locked", "check")}
    select, locked, check = map(read_json, (args.gates, args.locked, args.check))
    names = locked["selected_shared"]
    if (select.get("stage") != "select" or not select.get("mandatory_pass")
            or locked.get("gate_report_sha256") != hashes["gates"]
            or not set(names) <= set(select["eligible_shared"])
            or check.get("stage") != "check" or not check.get("mandatory_pass")
            or check.get("selected_shared") != names
            or check.get("locked_file_sha256") != hashes["locked"]
            or check.get("gate_report_sha256") != hashes["gates"]):
        raise ValueError("Full run needs matching, passing select/check gates and locked axes")
    scalers = [select["scaling"]["shared"][k] for k in names] + [select["scaling"]["rel"]]
    return dict(shared_axes=names, centers=[v["center"] for v in scalers],
                scales=[v["scale"] for v in scalers]), hashes


def beat_ordinals(channels):
    """Recover 0-based beat ordinals, including partial final leads at slot 256."""
    ch = np.asarray(channels)
    n = np.count_nonzero(ch == 1)
    live = np.count_nonzero(ch)
    pos = np.arange(live)
    if ((live and n == 0) or live != min(n*12, len(ch))
            or np.any(ch[:live] != (pos // max(n, 1) + 1)) or np.any(ch[live:] != 0)):
        raise ValueError("Unexpected original lead-major A0 sentence")
    out = np.full(len(ch), -1, dtype=np.int64)
    out[:live] = pos % max(n, 1)
    return out


class TrainingRecords(Dataset):
    def __init__(self, args, axes):
        self.axes = axes
        self.include_rel = not getattr(args, "without_rel", False)
        limit = args.smoke_records if args.budget == "smoke" else None
        table = pd.read_csv(args.manifest, nrows=limit, dtype={"study_id": str, "subject_id": str})
        # Preserve the upstream A0 reader's mmap and strict source-index checks.
        translated = table.rename(columns={"study_id":"record_id", "cache_row":"source_row"})
        adapter = args.output / "cache_rows.csv"
        tmp = adapter.with_suffix(".csv.tmp")
        translated.to_csv(tmp, columns=["record_id", "source_row", "manifest_index", "batch"], index=False)
        os.replace(tmp, adapter)
        self.cache = A0ManifestDataset(args.cache, adapter)
        self.measurements = None
        if args.stage == "teacher":
            self.measurements = []
            indices = [SHARED.index(name) for name in axes]
            with gzip.open(args.measurements, "rb") as stream:
                for row in table.itertuples(index=False):
                    try:
                        m = pickle.load(stream)
                    except EOFError as exc:
                        raise ValueError("Truncated teacher measurements") from exc
                    if ((str(m["study_id"]), str(m["subject_id"]), int(m["batch"]), int(m["cache_row"]))
                            != (row.study_id, row.subject_id, row.batch, row.cache_row)):
                        raise ValueError("Teacher measurements are not aligned to the manifest")
                    base = m["base"]
                    count = len(m["peaks"])
                    shared = np.asarray(base["shared"], dtype=np.float32)
                    opportunity = np.asarray(base["shared_opportunity"])
                    if (shared.shape != (count, len(SHARED)) or opportunity.shape != shared.shape
                            or opportunity.dtype != np.bool_):
                        raise ValueError("Invalid shared measurements or opportunity mask")
                    shared = np.where(opportunity & np.isfinite(shared), shared, np.nan)
                    rel = None
                    if self.include_rel:
                        rel = np.where(base["rel_opportunity"], base["rel"], np.nan).astype("float32")
                        if rel.shape != (count, 12):
                            raise ValueError("Invalid measured Rel table")
                    self.measurements.append((shared[:, indices], rel))
                if limit is None and stream.read(1):
                    raise ValueError("Teacher measurement stream has extra records")

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, i):
        x, ch, tm = self.cache[i]
        beats = beat_ordinals(ch)
        basic = x, ch, tm, torch.from_numpy(beats)
        if self.measurements is None:
            return basic
        shared, rel = self.measurements[i]
        live = beats >= 0
        if live.sum() != min(12*len(shared), len(beats)):
            raise ValueError("Measurement beats disagree with A0 patch count")
        if np.count_nonzero(ch.numpy() == 1) != min(len(shared), len(beats)):
            raise ValueError("Measurement beats disagree with A0 lead I")
        shared_count = len(self.axes)
        y = np.full((len(beats), shared_count + int(self.include_rel)), np.nan, np.float32)
        y[live, :shared_count] = shared[beats[live]]
        if self.include_rel:
            y[live, -1] = rel[beats[live], ch.numpy()[live] - 1]
        return basic + (torch.from_numpy(y),)


def supervised_counts(packs):
    total = None
    for _, channels, _, beats, labels in packs:
        valid = torch.isfinite(labels) & ((channels > 0) & (beats >= 0)).unsqueeze(-1)
        count = torch.zeros_like(valid, dtype=torch.int32)
        count.scatter_add_(1, beats.clamp_min(0).unsqueeze(-1).expand_as(count), valid.int())
        count = (count > 0).sum((0, 1))
        total = count if total is None else total + count
    return total


def train(args):
    from axis_vq.train_teacher import learning_rate
    from modeling_pretrain import HeartLang, random_masking
    from utils.optim_factory import get_parameter_groups

    if args.stage == "teacher" and not args.measurements:
        raise ValueError("Teacher stage requires measured aligned waveforms")
    if args.stage == "backbone" and not args.teacher:
        raise ValueError("Backbone stage requires a completed teacher")
    config, gate_hashes = axis_configuration(args)
    full = args.budget == "full"
    manifest_hash = file_sha256(args.manifest)
    receipt_path = args.manifest.parent / "manifests.json"
    receipt = read_json(receipt_path) if receipt_path.exists() else {}
    if full and (receipt.get("hashes", {}).get(args.stage) != manifest_hash or
                 receipt.get("profile") != "A0" or (args.stage == "teacher" and
                 receipt["counts"]["teacher"]["records"] != 80004)):
        raise ValueError("Require original A0 patient-disjoint production manifest and hash")
    if args.stage == "backbone":
        teacher_file = torch.load(args.teacher, map_location="cpu", weights_only=False)
        old = teacher_file["identity"]
        if (old["stage"] != "teacher" or old["budget"] != args.budget
                or old["axis_config"] != config or old["gate_hashes"] != gate_hashes):
            raise ValueError("Teacher configuration, budget or locked axes mismatch")
        if "axes_profile" in gate_hashes and (old.get("axes_profile_sha256") != gate_hashes["axes_profile"]
                or teacher_file.get("step") != old["total_updates"]):
            raise ValueError("Expected the completed teacher from this eight-axis profile")
        if full and old["manifest_sha256"] != receipt["hashes"]["teacher"]:
            raise ValueError("Teacher fitted on different patients")
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    if amp:
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    ds = TrainingRecords(args, config["shared_axes"])
    micro = args.microbatch or (64 if full else min(2, len(ds)))
    effective = 512 if full else micro
    if micro < 1 or effective % micro or effective > len(ds):
        raise ValueError("Invalid effective/micro batch for available records")
    steps = len(ds) // effective
    epochs = 100 if args.stage == "teacher" else 30
    total = steps*epochs if full else 1
    root = Path(__file__).resolve().parents[1]
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                         text=True, capture_output=True)
    source_paths = ["axis_vq/continuous_train.py", "axis_vq/continuous_teacher.py",
                    "axis_vq/production_data.py", "axis_vq/continuous_gates.py", "axis_vq/continuous_data.py",
                    "axis_vq/mimic_concepts.py", "backbone_vqhbr.py", "modeling_pretrain.py",
                    "axis_vq/train_teacher.py", "utils/optim_factory.py", "utils/utils.py"]
    teacher_model = {} if full else {"embed_dim":48, "encoder_depth":1, "decoder_depth":1,
                                     "heads":2, "mlp_dim":96, "latent_dim":32}
    if args.stage == "backbone":
        # Initialize the supervised probe-compatible student first, as in the A0 runner.
        model = HeartLang(vocab_size=len(config["centers"])).to(device)
        with torch.random.fork_rng(devices=[]):
            frozen = ContinuousAxisTeacher(**config, **teacher_model)
        frozen.load_state_dict(teacher_file["model"])
        del teacher_file
        frozen.eval().requires_grad_(False).to(device)
    else:
        model = ContinuousAxisTeacher(**config, **teacher_model).to(device)
    teacher_stage = args.stage == "teacher"
    peak, decay, betas = (5e-5, 1e-4, (.9,.99)) if teacher_stage else (5e-4, .05, (.9,.98))
    groups = get_parameter_groups(model, weight_decay=decay)
    optimizer = torch.optim.AdamW(groups, lr=peak, betas=betas, eps=1e-8)
    # A one-step wiring test must update weights even when the default FP16
    # loss scale would skip its first step. Production keeps the A0 AMP policy.
    mixed_precision = amp and full
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision)
    schedule = None
    if full and not teacher_stage:
        from utils.utils import cosine_scheduler
        schedule = cosine_scheduler(peak, 1e-5, 200, steps, warmup_epochs=5)
    identity = dict(stage=args.stage, budget=args.budget, provisional=not full, seed=seed,
                    axis_config=config, teacher_model=teacher_model, gate_hashes=gate_hashes,
                    manifest_sha256=manifest_hash, used_studies_sha256=ds.cache.record_ids_sha256,
                    records=len(ds), cache=str(args.cache.resolve()), effective_batch=effective,
                    microbatch=micro, epochs=epochs if full else None, total_updates=total,
                    peak_lr=peak, betas=list(betas), wd=decay, git=git.stdout.strip(),
                    source_sha256={name:file_sha256(root/name) for name in source_paths},
                    protocol_sha256=receipt.get("protocol_sha256"),
                    measurements_sha256=file_sha256(args.measurements) if teacher_stage else None,
                    teacher_sha256=None if teacher_stage else file_sha256(args.teacher))
    if "axes_profile" in gate_hashes:
        identity.update(axes_profile_sha256=gate_hashes["axes_profile"],
                        protocol_sha256=read_json(args.axes_profile)["protocol_sha256"],
                        manifest_protocol_sha256=receipt.get("protocol_sha256"))
    config_path = args.output / "config.json"
    if config_path.is_file() and read_json(config_path)["identity"] != identity:
        raise ValueError("Output directory belongs to another experiment")
    write_atomic(config_path, dict(identity=identity, device=str(device),
                                   gpu=torch.cuda.get_device_name(device) if amp else None))
    checkpoint = args.output/"latest.pth"
    final = args.output/(args.stage+".pth")
    if final.is_file() and (args.output/"complete.json").is_file():
        if file_sha256(final) == read_json(args.output/"complete.json")["checkpoint_sha256"]:
            return
        raise ValueError("Final checkpoint did not match receipt")
    step = 0
    if checkpoint.exists():
        prev = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if prev["identity"] != identity:
            raise ValueError("Invalid resume identity")
        model.load_state_dict(prev["model"])
        optimizer.load_state_dict(prev["optimizer"])
        scaler.load_state_dict(prev["scaler"])
        step = prev["step"]
        torch.set_rng_state(prev["cpu_rng"])
        if amp:
            torch.cuda.set_rng_state(prev["cuda_rng"], device=device)
        del prev
    while step < total:
        epoch, offset = divmod(step, steps)
        start = offset*effective
        end = min(steps,total-epoch*steps)*effective
        order = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed+epoch))
        batches = iter(DataLoader(ds, batch_size=micro, sampler=order[start:end].tolist(),
                                  pin_memory=amp, num_workers=args.workers,
                                  generator=torch.Generator().manual_seed(seed+epoch)))
        for _ in range(start, end, effective):
            started = time.monotonic()
            packs = [next(batches) for _ in range(effective//micro)]
            if teacher_stage:
                denom = supervised_counts(packs).to(device)
            if not full:
                lr = peak  # A smoke update actually adjusts the weights.
            elif teacher_stage:
                lr = learning_rate(step, steps, 100, 10)
            else:
                lr = float(schedule[step])
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            logs = torch.zeros(3, device=device)
            if teacher_stage and "axes_profile" in gate_hashes:
                axis_log = torch.zeros(len(config["shared_axes"]), device=device)
            for pack in packs:
                x,ch,tm,beats = (v.to(device, non_blocking=amp) for v in pack[:4])
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision):
                    if teacher_stage:
                        output = model(x, ch, tm, beats, pack[4].to(device, non_blocking=amp))
                        rec = output["reconstruction_loss"]/len(packs)
                        per_axis = output["per_axis_loss"] * output["valid_beats"] / denom.clamp_min(1)
                        aux = per_axis.sum() / (denom > 0).sum().clamp_min(1)
                        loss = rec + aux
                        logs[:2] += torch.stack((rec.detach(), aux.detach()))
                        if "axes_profile" in gate_hashes:
                            axis_log += per_axis.detach()
                    else:
                        mask = random_masking(x, .5)
                        with torch.no_grad():
                            truth = frozen.encode_axes(x,ch,tm,beats)
                        pred = model(x, mask_bool_matrix=mask, in_chan_matrix=ch, in_time_matrix=tm)
                        loss = frozen.masked_distillation_loss(pred, truth, mask)/len(packs)
                        logs[2] += loss.detach()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {args.stage} loss at step {step+1}")
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if not teacher_stage:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step <= 2 or step % 25 == 0 or step == total:
                vals = logs.tolist()
                data = dict(step=step, total_updates=total, epoch=epoch+1, stage=args.stage,
                            budget=args.budget, lr=lr, seconds_per_update=time.monotonic()-started,
                            amp_skipped=scaler.get_scale()<scale_before, reconstruction_loss=vals[0],
                            axis_loss=vals[1], masked_distillation_loss=vals[2])
                if teacher_stage and "axes_profile" in gate_hashes:
                    names = config["shared_axes"]
                    valid_counts = denom.tolist()
                    data["valid_beats"] = dict(zip(names, valid_counts))
                    data["per_axis_loss"] = dict(zip(names, [
                        v if n else None for v, n in zip(axis_log.tolist(), valid_counts)]))
                write_atomic(args.output/"progress.json", data)
                with (args.output/"steps.jsonl").open("a") as log:
                    log.write(json.dumps(data)+"\n")
                print(json.dumps(data),flush=True)
            if step == total or step % steps == 0 or step % args.checkpoint_every == 0:
                write_atomic(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                                             scaler=scaler.state_dict(), step=step, identity=identity,
                                             cpu_rng=torch.get_rng_state(),
                                             cuda_rng=torch.cuda.get_rng_state(device) if amp else None), True)
    proof = dict(axes_profile_sha256=gate_hashes["axes_profile"]) if "axes_profile" in gate_hashes else {}
    write_atomic(final, dict(model=model.state_dict(), epoch=epochs if full else 0,
                             step=step, identity=identity, locked_file_sha256=gate_hashes.get("locked"),
                             **proof), True)
    write_atomic(args.output/"complete.json", dict(stage=args.stage, budget=args.budget,
                 updates=step, checkpoint_sha256=file_sha256(final), provisional=not full, **proof))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["teacher", "backbone"])
    p.add_argument("--budget", choices=["smoke", "full"], required=True)
    for opt in ("manifest", "cache", "output"):
        p.add_argument("--"+opt, type=Path, required=True)
    for opt in ("measurements", "teacher", "gates", "locked", "check", "axes-profile"):
        p.add_argument("--"+opt, type=Path)
    p.add_argument("--without-rel", action="store_true", help="Use all eight fixed shared axes and fit-only scales")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke-records", type=int, default=2)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--checkpoint-every", type=int, default=250)
    args = p.parse_args()
    if args.smoke_records < 1 or args.workers < 0 or args.checkpoint_every < 1:
        p.error("Invalid record/worker/checkpoint settings")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/"stage.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
