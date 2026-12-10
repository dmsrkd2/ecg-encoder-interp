"""Matched full-cohort continuous-axis teacher and masked backbone for A0 or A0prime_v2."""
import argparse
import fcntl
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from axis_vq.continuous_train import (axis_configuration, read_json, supervised_counts, write_atomic)
from axis_vq.continuous_teacher import ContinuousAxisTeacher
from axis_vq.prime8_train import owned_reconstruction
from axis_vq.shared_full8_data import MatchedTrainingRecords
from axis_vq.production_data import file_sha256



VARIANTS = {"axes_a0": ("A0", "none"), "axes_v2": ("A0prime_v2", "own")}
ENRICHED = "5594be9ace2fa06eda0308a54f656b1d53e482d7cec32f3ee23ee6c21fdb5ff5"
ORDERED_IDS = "f879bc9d23a5ccf0be5c01a61d2f5b789ef20074d6eab0c403db94b104da1ce6"
PROFILE = "ae1a2fd5956edea3134dce04d228a5321352680a640ce088eb4c1ff6541475e1"


def validate_protocol(args):
    spec = read_json(args.run / "protocol.json")
    if (spec["records"] != 720031 or not spec["stages_use_same_records"]
            or spec["ordered_study_ids_sha256"] != ORDERED_IDS or spec["axis_manifest_sha256"] != ENRICHED
            or file_sha256(args.manifest) != ENRICHED or file_sha256(args.axes_profile) != PROFILE):
        raise ValueError("Unexpected matched study list or axis scaling profile")
    if args.budget == "full" and (args.seed != 0 or args.microbatch != 32):
        raise ValueError("Both continuous-axis arms use seed 0 and microbatch 32")
    if args.stage == "backbone":
        receipt_path = args.teacher.parent / "complete.json"
        done = read_json(receipt_path)
        if (done["stage"] != "teacher" or done["budget"] != args.budget
                or done["checkpoint_sha256"] != file_sha256(args.teacher)):
            raise ValueError("Require the completed teacher checkpoint of this arm")
        return {"teacher_receipt_sha256": file_sha256(receipt_path)}
    src = args.measurements.parent / "inputs.json"
    meta = read_json(src)
    if meta["manifest_sha256"] != ENRICHED:
        raise ValueError("Measurement inputs do not match the full ordered manifest")
    if args.budget == "full":
        expected = "A0_waveform_measurements" if args.arm == "axes_a0" else "A0prime_v2_waveform_measurements"
        done = read_json(args.measurements.parent / "complete.json")
        if (done["source"] != expected or done["manifest_sha256"] != ENRICHED
                or done["records"] != spec["records"] or done["targets_sha256"] != file_sha256(args.measurements)
                or done["inputs_sha256"] != file_sha256(src)):
            raise ValueError("Incomplete or mismatched targets for this arm")
    return {"target_inputs_sha256": file_sha256(src)}


def train(args):
    from axis_vq.train_teacher import learning_rate
    from modeling_pretrain import HeartLang, random_masking
    from utils.optim_factory import get_parameter_groups

    teacher_stage = args.stage == "teacher"
    if not args.without_rel or args.axes_profile is None:
        raise ValueError("This run requires the fixed eight-axis profile")
    variant, input_mask = VARIANTS[args.arm]
    checks = validate_protocol(args)
    if args.stage == "teacher" and not args.measurements:
        raise ValueError("Teacher stage requires measured aligned waveforms")
    if args.stage == "backbone" and not args.teacher:
        raise ValueError("Backbone stage requires a completed teacher")
    config, gate_hashes = axis_configuration(args)
    full = args.budget == "full"
    manifest_hash = file_sha256(args.manifest)
    if args.stage == "backbone":
        teacher_file = torch.load(args.teacher, map_location="cpu", weights_only=False)
        old = teacher_file["identity"]
        if (old.get("arm") != args.arm or old.get("cache") != str(args.cache.resolve())
                or old["stage"] != "teacher" or old["budget"] != args.budget
                or old["axis_config"] != config or old["gate_hashes"] != gate_hashes):
            raise ValueError("Teacher configuration, budget or locked axes mismatch")
        if "axes_profile" in gate_hashes and (old.get("axes_profile_sha256") != gate_hashes["axes_profile"]
                or teacher_file.get("step") != old["total_updates"]):
            raise ValueError("Expected the completed teacher from this eight-axis profile")
        if old["manifest_sha256"] != manifest_hash or (full and old["used_studies_sha256"] != ORDERED_IDS):
            raise ValueError("Teacher and backbone must use the same ordered studies")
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
    ds = MatchedTrainingRecords(args, config["shared_axes"], variant)
    if full and (len(ds) != 720031 or ds.cache.record_ids_sha256 != ORDERED_IDS):
        raise ValueError("Training records differ from the registered full cohort")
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
    source_paths = ["axis_vq/matched_axes_train.py", "axis_vq/shared_full8_data.py", "axis_vq/prime8_data.py", "axis_vq/prime8_train.py", "axis_vq/continuous_train.py", "axis_vq/continuous_teacher.py",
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
                    protocol_sha256=file_sha256(args.run / "protocol.json"),
                    measurements_sha256=file_sha256(args.measurements) if teacher_stage else None,
                    teacher_sha256=None if teacher_stage else file_sha256(args.teacher))
    if "axes_profile" in gate_hashes:
        identity.update(axes_profile_sha256=gate_hashes["axes_profile"],
                        axis_profile_protocol_sha256=read_json(args.axes_profile)["protocol_sha256"])
    identity.update(arm=args.arm, tokenizer_variant=variant, input_mask=input_mask,
                    teacher_input="continuous_v2" if input_mask == "own" else "A0",
                    reconstruction="owned_reconstruction" if input_mask == "own" else "word_mse",
                    backbone_target="frozen_teacher_continuous_8", **checks)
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
        if prev["identity"] != identity or not 0 <= prev["step"] <= total:
            raise ValueError("Invalid resume identity")
        model.load_state_dict(prev["model"])
        optimizer.load_state_dict(prev["optimizer"])
        scaler.load_state_dict(prev["scaler"])
        step = prev["step"]
        torch.set_rng_state(prev["cpu_rng"])
        if amp:
            torch.cuda.set_rng_state(prev["cuda_rng"], device=device)
        del prev
    log_path = args.output / "steps.jsonl"
    if log_path.exists():
        kept = [line for line in log_path.read_text().splitlines(keepends=True)
                if line.endswith("\n") and json.loads(line)["step"] <= step]
        temp = log_path.with_suffix(".tmp")
        temp.write_text("".join(kept))
        temp.replace(log_path)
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
                denom = supervised_counts([pack[:5] for pack in packs]).to(device)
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
                own = pack[-1].to(device, non_blocking=amp) if input_mask == "own" else None
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=mixed_precision):
                    if teacher_stage:
                        output = model(x, ch, tm, beats, pack[4].to(device, non_blocking=amp))
                        rec = output["reconstruction_loss"] if own is None else owned_reconstruction(output["reconstruction"], x, own)
                        rec = rec / len(packs)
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
                        student_input = x if own is None else x * own
                        pred = model(student_input, mask_bool_matrix=mask, in_chan_matrix=ch, in_time_matrix=tm)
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
    arm_args = argparse.Namespace(tokenizer_variant=variant, input_mask=input_mask)
    write_atomic(final, dict(model=model.state_dict(), args=arm_args, epoch=epochs if full else 0,
                             step=step, identity=identity, locked_file_sha256=gate_hashes.get("locked"),
                             **proof), True)
    write_atomic(args.output/"complete.json", dict(stage=args.stage, budget=args.budget,
                 updates=step, checkpoint_sha256=file_sha256(final), provisional=not full, **proof))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["teacher", "backbone"])
    p.add_argument("--arm", choices=VARIANTS, required=True)
    p.add_argument("--run", type=Path, required=True)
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
