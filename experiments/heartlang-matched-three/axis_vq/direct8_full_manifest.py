"""Bind direct waveform supervision to the complete original HeartLang pretraining split."""
import argparse
import fcntl
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq.continuous_data import upstream, waveform_index
from axis_vq.direct8_prepare import COLUMNS
from axis_vq.mimic_concepts import SHARED_AXES
from axis_vq.shared8_prepare import save_json, save_once, sha


TRAIN_SHA = "7d08440b53a3559775bd8ce19a99e7f22f4ecc37c33c5e17f16992d604b96415"
FIT_SHA = "4be4f8a1cd3efa01d8b09141ec6d6a1be18bcffc1488573570dba4874af41268"
TRAIN_RECORDS = 720031
FIT_RECORDS = 16000
FULL_PROTOCOL = Path(__file__).with_name("direct8_full_protocol.json")
SOURCE_DTYPES = {"record_id": str, "manifest_index": "int64", "batch": "int64",
                 "source_row": "int64", "cache_row": "int64"}


def enrich(source, index):
    """Read archive entries in source order and verify study IDs at their original archive rows."""
    offsets = source.manifest_index.to_numpy()
    if (len(source) != TRAIN_RECORDS or source[list(SOURCE_DTYPES)].isna().any().any()
            or source.record_id.duplicated().any() or source.manifest_index.duplicated().any()
            or source.duplicated(["batch", "cache_row"]).any()
            or (source[["batch", "cache_row", "manifest_index"]] < 0).any().any()
            or not source.cache_row.equals(source.source_row)
            or source.manifest_index.max() >= len(index)):
        raise ValueError("Unexpected original HeartLang training IDs or cache rows")
    info = index.iloc[offsets].reset_index(drop=True)
    if (not np.array_equal(info.study_id, source.record_id)
            or info[["study_id", "subject_id", "path"]].isna().any().any() or info.path.duplicated().any()):
        raise ValueError("Archive IDs or paths disagree with the original ordered training rows")
    for col in ("manifest_index", "batch", "cache_row"):
        info[col] = source[col].to_numpy()
    return info[list(COLUMNS)]


def publish_frame(frame, path):
    tmp = path.with_suffix(".csv.partial")
    frame.to_csv(tmp, index=False)
    digest = sha(tmp)
    if path.exists():
        if sha(path) != digest:
            raise ValueError(f"Existing immutable manifest differs: {path}")
        tmp.unlink()
    else:
        tmp.replace(path)
    return digest


def initialize(args):
    parent, out = args.parent, args.out
    if parent.resolve() == out.resolve():
        raise ValueError("Choose a new directory for full pretraining")
    source_bytes = args.full_train.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != TRAIN_SHA:
        raise ValueError("Input full_train.csv differs from the known original HeartLang train SHA256")
    source = pd.read_csv(io.BytesIO(source_bytes), dtype=SOURCE_DTYPES, usecols=list(SOURCE_DTYPES))
    if len(source) != TRAIN_RECORDS:
        raise ValueError("Unexpected original training count")

    spec = FULL_PROTOCOL
    protocol = json.loads(spec.read_text())
    original_protocol = sha(parent / "protocol.json")
    parent_receipt = parent / "manifests.json"
    prior = json.loads(parent_receipt.read_text())
    parent_profile = parent / "axes_profile.json"
    profile = json.loads(parent_profile.read_text())
    fit_path = parent / "fit.csv"
    fit_bytes = fit_path.read_bytes()
    if (protocol.get("objective") != "direct_measured_shared8"
            or protocol.get("shared_axes") != list(SHARED_AXES) or protocol.get("include_rel") is not False
            or prior.get("objective") != protocol["objective"] or prior.get("profile") != "A0"
            or prior.get("seed") != 0 or prior.get("protocol_sha256") != original_protocol
            or prior["hashes"]["fit"] != FIT_SHA or prior["counts"]["fit"]["records"] != FIT_RECORDS
            or hashlib.sha256(fit_bytes).hexdigest() != FIT_SHA
            or profile.get("objective") != prior["objective"] or profile.get("shared_axes") != list(SHARED_AXES)
            or profile.get("protocol_sha256") != original_protocol or profile.get("include_rel") is not False
            or profile.get("fit_manifest_sha256") != FIT_SHA or profile.get("fit_records") != FIT_RECORDS):
        raise ValueError("Source fit data, axis profile or protocols differ")
    fit = pd.read_csv(io.BytesIO(fit_bytes), dtype={"study_id": str, "subject_id": str, "path": str})
    if len(fit) != FIT_RECORDS or fit.study_id.duplicated().any():
        raise ValueError("Unexpected calibration record IDs")
    index = waveform_index(upstream(args.reference_repo), args.archive)
    expanded = enrich(source, index)
    expected_fit = expanded.set_index("study_id").reindex(fit.study_id).reset_index()
    if not fit[list(COLUMNS)].equals(expected_fit[list(COLUMNS)]):
        raise ValueError("Calibration studies or cache rows differ from the full training source")

    protocol_hash = sha(spec)
    save_once(out / "full_train.csv", source_bytes)
    save_once(out / "fit.csv", fit_bytes)
    save_once(out / "protocol.json", spec.read_bytes())
    enriched_hash = publish_frame(expanded, out / "backbone.csv")
    ids_hash = hashlib.sha256(("\n".join(source.record_id) + "\n").encode()).hexdigest()
    receipt = dict(objective=protocol["objective"], profile="A0", seed=0, protocol_sha256=protocol_hash,
                   hashes=dict(fit=FIT_SHA, backbone=enriched_hash, full_train=TRAIN_SHA),
                   source_train_path=str(args.full_train.resolve()), source_train_sha256=TRAIN_SHA,
                   ordered_study_ids_sha256=ids_hash, base_receipt_sha256=sha(parent_receipt),
                   fit_overlap_records=len(fit), fit_overlap_patients=int(fit.subject_id.nunique()),
                   counts=dict(fit=dict(records=len(fit), patients=int(fit.subject_id.nunique())),
                               backbone=dict(records=len(expanded), patients=int(expanded.subject_id.nunique()))))
    profile.update(protocol_sha256=protocol_hash, source_fit_profile_sha256=sha(parent_profile))
    save_json(out / "axes_profile.json", profile)
    save_json(out / "manifests.json", receipt)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("full-train", "archive", "reference-repo", "parent", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "manifest.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(initialize(args)), flush=True)


if __name__ == "__main__":
    main()
