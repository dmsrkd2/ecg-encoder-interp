"""Train original-split A0 or A0prime_v2 eight-axis teachers and masked students."""
import argparse
import fcntl
import gzip
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq.continuous_gates import ANGLES, SHARED, fit_one
from axis_vq.continuous_train import read_json, write_atomic
from axis_vq.matched_axes_train import VARIANTS
from axis_vq.paper8_optimization import train
from axis_vq.production_data import file_sha256


TRAIN_MANIFEST = "7d08440b53a3559775bd8ce19a99e7f22f4ecc37c33c5e17f16992d604b96415"
VAL_MANIFEST = "ef1d2a4f583c9abde1a7f7131998bd611659ab91d09d7d2a49de71ca98ee7aa9"
BACKBONE_CSV = "5594be9ace2fa06eda0308a54f656b1d53e482d7cec32f3ee23ee6c21fdb5ff5"
TEACHER_CSV = "3981171bf15ffbb2276bf0c15b49ed950becbe88a1a1ff54e62c7a7314b34a72"
STAGES = {
    "teacher": dict(split="val", records=80004, epochs=100, lr_schedule_epochs=100, warmup_epochs=10,
                    official_manifest_sha256=VAL_MANIFEST, ordered_ids="ca6cab676eb9d293b8ae9360db7625290b2fc5476befa5c39477aa4017989bb3"),
    "backbone": dict(split="train", records=720031, epochs=30, lr_schedule_epochs=200, warmup_epochs=5,
                     official_manifest_sha256=TRAIN_MANIFEST, ordered_ids="f879bc9d23a5ccf0be5c01a61d2f5b789ef20074d6eab0c403db94b104da1ce6"),
}
ARRAYS = ("data", "data_in_chans", "data_in_times", "record_ids", "record_indices")


def require_fields(actual, expected, source):
    for field, value in expected.items():
        if actual.get(field) != value:
            raise ValueError(f"{source}: unexpected {field}")


def check_protocol(args):
    path = args.run / "protocol.json"
    spec = read_json(path)
    args.arm = spec["arm"]
    args.variant, args.input_mask = VARIANTS[args.arm]
    require_fields(spec, dict(tokenizer_variant=args.variant, input_mask=args.input_mask, include_rel=False,
                              shared_axes=list(SHARED), coordinate_scaling_source="teacher_split_only",
                              stages_use_same_records=False, seed=0, microbatch=32, effective_batch=512), path)
    for stage, expected in STAGES.items():
        fields = {key: value for key, value in expected.items() if key != "ordered_ids"}
        steps = expected["records"] // 512
        require_fields(spec["stages"][stage], dict(**fields, optimizer_updates_per_epoch=steps,
                                                   scheduled_updates=steps * expected["epochs"]), path)
    return spec, file_sha256(path)


def verify_records(args, source_cache, manifest_hash, cache_hashes):
    stage = STAGES[args.stage]
    split = stage["split"]
    official = args.data_root / "phase2/manifests/mimic" / f"full_{split}.csv"
    if file_sha256(official) != stage["official_manifest_sha256"] or file_sha256(args.manifest) != manifest_hash:
        raise ValueError(f"Incorrect {split} manifest")
    limit = None if args.budget == "full" else args.smoke_records
    source = pd.read_csv(official, nrows=limit, dtype={"record_id": str})
    actual = pd.read_csv(args.manifest, nrows=limit, dtype={"study_id": str})
    columns = ["manifest_index", "batch", "cache_row"]
    if (len(source) != (limit or stage["records"]) or not actual.study_id.equals(source.record_id)
            or not source.cache_row.equals(source.source_row) or not source[columns].equals(actual[columns])):
        raise ValueError(f"{args.stage} records do not match the original ordered {split} split")
    ids_hash = hashlib.sha256(("\n".join(source.record_id) + "\n").encode()).hexdigest()
    if limit is None and ids_hash != stage["ordered_ids"]:
        raise ValueError(f"Unexpected ordered {split} record IDs")
    for number, group in source.groupby("batch", sort=False):
        folder = source_cache / f"batch_{number}"
        view = args.cache / folder.name
        summary = read_json(folder / "cache_summary.json")
        if file_sha256(folder / "cache_summary.json") != cache_hashes[folder.name]:
            raise ValueError(f"Changed cache receipt at {folder}")
        require_fields(summary, {"variant": args.variant}, folder)
        require_fields(summary["receipt"]["recipe"], {"variant": args.variant, "fs": 100,
                       "token_len": 96, "max_len": 256, "used_channels": list(range(12))}, folder)
        arrays = ARRAYS
        if args.input_mask == "own":
            mask = np.load(folder / f"{split}_own_mask.npy", mmap_mode="r", allow_pickle=False)
            if mask.shape != (summary["splits"][split]["rows"], 256, 96) or mask.dtype != np.uint8:
                raise ValueError(f"Incorrect ownership mask shape or dtype at {folder}")
            arrays += ("own_mask",)
        for array in arrays:
            if (view / f"train_{array}.npy").resolve(strict=True) != (folder / f"{split}_{array}.npy").resolve(strict=True):
                raise ValueError(f"Training loader does not point to the requested {split} cache ({folder}, {array})")
        ids = np.load(folder / f"{split}_record_ids.npy", mmap_mode="r", allow_pickle=False)
        indices = np.load(folder / f"{split}_record_indices.npy", mmap_mode="r", allow_pickle=False)
        rows = group.source_row.to_numpy()
        if (len(ids) != summary["splits"][split]["rows"] or indices.shape != ids.shape
                or rows.min() < 0 or rows.max() >= len(ids)
                or not np.array_equal(ids[rows], group.record_id.to_numpy())
                or not np.array_equal(indices[rows], group.manifest_index.to_numpy())):
            raise ValueError(f"{folder}: cached IDs or original archive rows disagree with {split} manifest")
    return len(source), ids_hash


def smoke_profile(args, reference_run):
    data = reference_run / "data"
    targets = data / "targets/smoke.pkl.gz"
    table = pd.read_csv(data / "teacher.csv", nrows=args.smoke_records, dtype={"study_id": str, "subject_id": str})
    if file_sha256(data / "teacher.csv") != TEACHER_CSV:
        raise ValueError("Unexpected shared smoke scaling cohort")
    receipt = read_json(data / "targets/chunks/0000000-0000016/chunk.json")
    digest = file_sha256(targets)
    require_fields(receipt, dict(begin=0, end=len(table), manifest_sha256=TEACHER_CSV, sha256=digest), targets)
    values, subjects = [], []
    with gzip.open(targets, "rb") as stream:
        for row in table.itertuples(index=False):
            item = pickle.load(stream)
            if (str(item["study_id"]), str(item["subject_id"])) != (row.study_id, row.subject_id):
                raise ValueError("Shared smoke target order differs from the teacher manifest")
            measures = item["base"]
            values.append(np.where(measures["shared_opportunity"], measures["shared"], np.nan))
            subjects.extend([row.subject_id] * len(item["peaks"]))
        if stream.read(1):
            raise ValueError("Shared smoke measurement stream contains extra records")
    x, sids = np.concatenate(values), np.unique(subjects, return_inverse=True)[1]
    scaling = {}
    for i, axis in enumerate(SHARED):
        valid = np.isfinite(x[:, i])
        scaling[axis] = fit_one(x[valid, i], sids[valid], axis in ANGLES)
        if not scaling[axis]["nondegenerate"]:
            raise ValueError(f"Degenerate smoke scale for {axis}")
    value = dict(profile="A0_shared8_without_rel", shared_axes=list(SHARED), include_rel=False,
                 protocol_sha256=file_sha256(reference_run / "protocol.json"), scaling={"shared": scaling},
                 fit_split="val", fit_records=len(table), fit_manifest_sha256=TEACHER_CSV,
                 fit_measurements_sha256=digest, provisional=True)
    # Each budget has independent artifacts. Both arms produce byte-identical shared smoke scales.
    args.axes_profile = args.output / "smoke_axes_profile.json"
    write_atomic(args.axes_profile, value)


def verified_inputs(args):
    data = args.run / "data"
    spec, protocol_hash = check_protocol(args)
    full = args.budget == "full"
    manifests = read_json(data / "manifests.json")
    hashes = manifests["hashes"]
    require_fields(manifests, dict(official_val_sha256=VAL_MANIFEST, official_train_sha256=TRAIN_MANIFEST,
                                   teacher_ordered_ids_sha256=STAGES["teacher"]["ordered_ids"],
                                   teacher_records=80004, teacher_manifest_sha256=hashes["teacher"],
                                   profile=args.variant, protocol_sha256=protocol_hash), data / "manifests.json")
    require_fields(hashes, {"teacher": TEACHER_CSV, "backbone": BACKBONE_CSV}, data / "manifests.json")
    targets = data / "targets"
    inputs = read_json(targets / "inputs.json")
    require_fields(inputs, dict(source_split="val", manifest_sha256=hashes["teacher"], protocol_sha256=protocol_hash,
                                official_manifest_sha256=VAL_MANIFEST, ordered_study_ids_sha256=STAGES["teacher"]["ordered_ids"]),
                   targets / "inputs.json")
    expected_source = args.variant + "_waveform_measurements"
    reference_run = args.run if args.arm == "axes_a0" else Path(spec["shared_axis_profile_from"]).parents[1]
    reference_protocol = reference_run / "protocol.json"
    require_fields(read_json(reference_protocol), dict(arm="axes_a0", coordinate_scaling_source="teacher_split_only"),
                   reference_protocol)
    if full:
        receipt_path = targets / "complete.json"
        target_receipt = read_json(receipt_path)
        require_fields(target_receipt, dict(records=80004, source=expected_source, include_rel=False,
                       shared_axes=list(SHARED), manifest_sha256=TEACHER_CSV,
                       inputs_sha256=file_sha256(targets / "inputs.json")), receipt_path)
        shared_profile = reference_run / "data/axes_profile.json"
        if args.axes_profile.resolve(strict=True) != shared_profile.resolve(strict=True):
            raise ValueError("Both arms must use the same A0 teacher-validation scaling")
        reference_done = read_json(reference_run / "data/targets/complete.json")
        require_fields(reference_done, dict(records=80004, source="A0_waveform_measurements",
                       manifest_sha256=TEACHER_CSV), reference_run)
        require_fields(read_json(args.axes_profile), dict(fit_records=80004, fit_split="val",
                       fit_manifest_sha256=TEACHER_CSV, fit_measurements_sha256=reference_done["targets_sha256"],
                       protocol_sha256=file_sha256(reference_protocol)), args.axes_profile)
        target_hash = target_receipt["targets_sha256"]
    else:
        smoke_profile(args, reference_run)
        if args.arm == "axes_a0":
            receipt_path = targets / "chunks/0000000-0000016/chunk.json"
            target_receipt = read_json(receipt_path)
            require_fields(target_receipt, dict(begin=0, end=args.smoke_records, manifest_sha256=TEACHER_CSV),
                           receipt_path)
            target_hash = target_receipt["sha256"]
        else:
            receipt_path = targets / "smoke.json"
            target_receipt = read_json(receipt_path)
            require_fields(target_receipt, dict(smoke_records=args.smoke_records, source=expected_source,
                           source_split="val", manifest_sha256=TEACHER_CSV,
                           inputs_sha256=file_sha256(targets / "inputs.json")), receipt_path)
            target_hash = target_receipt["smoke_sha256"]
    cache_name = "MIMIC-IV_QRS" if args.arm == "axes_a0" else "MIMIC-IV_QRS_A0prime_v2"
    source_cache = args.data_root / "phase2/caches/full" / cache_name
    if (Path(manifests["canonical_cache"]).resolve(strict=True) != source_cache.resolve(strict=True)
            or inputs["cache_summary_sha256"] != manifests["cache_summary_sha256"]):
        raise ValueError("Measurement and trained cache receipts disagree")
    args.cache = data / "val-cache" if args.stage == "teacher" else source_cache
    args.manifest = data / (args.stage + ".csv")
    records, ordered = verify_records(args, source_cache, hashes[args.stage], manifests["cache_summary_sha256"])
    stage = STAGES[args.stage]
    result = dict(stage=args.stage, budget=args.budget, arm=args.arm, tokenizer_variant=args.variant, input_mask=args.input_mask,
                  seed=0, split=stage["split"], records=records, total_split_records=stage["records"],
                  manifest_sha256=hashes[args.stage], official_manifest_sha256=stage["official_manifest_sha256"],
                  used_studies_sha256=ordered, full_ordered_studies_sha256=stage["ordered_ids"],
                  profile_sha256=file_sha256(args.axes_profile), protocol_sha256=protocol_hash,
                  target_receipt_sha256=file_sha256(receipt_path), target_inputs_sha256=file_sha256(targets / "inputs.json"),
                  teacher_manifest_sha256=hashes["teacher"], launcher_sha256=file_sha256(__file__))
    if args.stage == "teacher":
        args.measurements = targets / ("targets.pkl.gz" if full else "smoke.pkl.gz")
        if file_sha256(args.measurements) != target_hash:
            raise ValueError("Teacher measurements do not match the measured validation set")
    else:
        teacher_dir = args.output.parent / "teacher"
        args.teacher = teacher_dir / "teacher.pth"
        proof_path = teacher_dir / "paper8_complete.json"
        proof = read_json(proof_path)
        require_fields(proof, dict(stage="teacher", budget=args.budget, split="val", arm=args.arm,
                                   records=80004 if full else records, official_manifest_sha256=VAL_MANIFEST,
                                   manifest_sha256=hashes["teacher"], profile_sha256=result["profile_sha256"],
                                   protocol_sha256=protocol_hash, launcher_sha256=result["launcher_sha256"],
                                   target_receipt_sha256=result["target_receipt_sha256"],
                                   full_ordered_studies_sha256=STAGES["teacher"]["ordered_ids"],
                                   updates=15600 if full else 1, checkpoint_sha256=file_sha256(args.teacher)), proof_path)
        result.update(teacher_sha256=proof["checkpoint_sha256"], teacher_receipt_sha256=file_sha256(proof_path))
    return result


def run(args):
    proof = verified_inputs(args)
    registration = args.output / "paper8_inputs.json"
    if registration.is_file():
        if read_json(registration) != proof:
            raise ValueError("Existing stage belongs to a different paper8 training configuration")
    elif any((args.output / name).exists() for name in ("config.json", "latest.pth", "complete.json")):
        raise ValueError("Unregistered training output in the paper8 stage directory")
    else:
        write_atomic(registration, proof)
    train(args, proof)
    config = read_json(args.output / "config.json")["identity"]
    final = args.output / (args.stage + ".pth")
    full = args.budget == "full"
    updates = STAGES[args.stage]["records"] // 512 * STAGES[args.stage]["epochs"] if full else 1
    require_fields(config, dict(stage=args.stage, budget=args.budget, records=proof["records"],
                                manifest_sha256=proof["manifest_sha256"], used_studies_sha256=proof["used_studies_sha256"],
                                teacher_sha256=proof.get("teacher_sha256"), total_updates=updates, seed=0,
                                axes_profile_sha256=proof["profile_sha256"], effective_batch=512 if full else args.microbatch,
                                epochs=STAGES[args.stage]["epochs"] if full else None), args.output / "config.json")
    digest = file_sha256(final)
    require_fields(read_json(args.output / "complete.json"),
                   dict(checkpoint_sha256=digest, stage=args.stage, budget=args.budget,
                        provisional=not full, updates=updates), args.output / "complete.json")
    write_atomic(args.output / "paper8_complete.json",
                 dict(**proof, updates=updates, epochs=config["epochs"], checkpoint_sha256=digest,
                      config_sha256=file_sha256(args.output / "config.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("HEARTLANG_DATA"),
                        required=not os.environ.get("HEARTLANG_DATA"))
    parser.add_argument("--budget", choices=("smoke", "full"), default="full")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()
    args.smoke_records = 16
    full = args.budget == "full"
    if args.workers is None:
        args.workers = 4 if full else 0
    if args.workers < 0 or args.checkpoint_every < 1:
        parser.error("workers must be nonnegative and checkpoint-every must be positive")
    args.run = args.run.resolve(strict=True)
    args.data_root = args.data_root.resolve(strict=True)
    args.output = (args.run if full else args.run / "smoke") / args.stage
    args.axes_profile = args.run / "data/axes_profile.json"
    args.without_rel, args.seed, args.microbatch = True, 0, (32 if full else 2)
    args.gates = args.locked = args.check = args.measurements = args.teacher = None
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "stage.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
