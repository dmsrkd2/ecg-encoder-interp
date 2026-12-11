"""Prepare original A0 MIMIC validation records as the teacher's eight-axis training input."""
import argparse
import fcntl
import gzip
import hashlib
import json
import multiprocessing
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq import continuous_data as waveform
from axis_vq.continuous_gates import ANGLES, SHARED, fit_one
from axis_vq.direct8_full_manifest import SOURCE_DTYPES, TRAIN_RECORDS, TRAIN_SHA, enrich, publish_frame
from axis_vq.direct8_prepare import COLUMNS, build_streams, combine_gzip, compact_record, publish_chunk
from axis_vq.paper8_init import REFERENCE, preparation_reference
from axis_vq.shared8_prepare import save_json, sha

VAL_RECORDS = 80004
VAL_SHA = "ef1d2a4f583c9abde1a7f7131998bd611659ab91d09d7d2a49de71ca98ee7aa9"
VAL_IDS_SHA = "ca6cab676eb9d293b8ae9360db7625290b2fc5476befa5c39477aa4017989bb3"
BACKBONE_SHA = "5594be9ace2fa06eda0308a54f656b1d53e482d7cec32f3ee23ee6c21fdb5ff5"


def link_source(link, source):
    if not link.is_symlink() and not link.exists():
        link.symlink_to(source.absolute())
    if not link.is_symlink() or link.resolve(strict=True) != source.resolve(strict=True):
        raise ValueError(f"Unexpected existing cache or manifest link at {link}")


def validation_cache(table, root, view, reference):
    """Adapt the historical train-only A0 reader to an independently checked val-only view."""
    sources = {name: sha(reference / name) for name in (
        "QRSTokenizer.py", "a0prime_tokenizer.py", "scripts/a0prime/datasets_io.py")}
    identity = {}
    for batch, part in table.groupby("batch", sort=False):
        folder = root / f"batch_{batch}"
        links = view / folder.name
        links.mkdir(parents=True, exist_ok=True)
        summary_file = folder / "cache_summary.json"
        summary = json.loads(summary_file.read_text())
        recipe = summary["receipt"]["recipe"]
        if (summary["variant"] != "A0" or recipe["sources"] != sources
                or summary["splits"]["val"]["rows"] != len(part)):
            raise ValueError(f"A0 validation cache or extraction recipe mismatch in {folder}")
        arrays = {}
        for key, tail in (("record_ids", ()), ("record_indices", ()), ("data", (256, 96)),
                          ("data_in_chans", (256,)), ("data_in_times", (256,))):
            raw = folder / f"val_{key}.npy"
            arr = np.load(raw, mmap_mode="r", allow_pickle=False)
            if arr.shape != (len(part), *tail):
                raise ValueError(f"Unexpected validation cache shape {raw}")
            if key in ("record_ids", "record_indices"):
                arrays[key] = arr
            link_source(links / f"train_{key}.npy", raw)
        offsets = part.cache_row.to_numpy()
        if (not np.array_equal(np.sort(offsets), np.arange(len(part)))
                or not np.array_equal(arrays["record_ids"][offsets].astype(str), part.record_id)
                or not np.array_equal(arrays["record_indices"][offsets], part.manifest_index)):
            raise ValueError(f"Official validation IDs, order or physical source rows differ at {folder}")
        link_source(links / "cache_summary.json", summary_file)
        identity[folder.name] = sha(summary_file)
    return identity


def fit_profile(manifest, targets, output, protocol_hash):
    """Fit patient-weighted scales strictly on records used to train this teacher."""
    matrix = []
    patient_rows = []
    patients = {}
    n_records = 0
    with gzip.open(targets, "rb") as stream:
        for row in manifest.itertuples(index=False):
            item = pickle.load(stream)
            if (item["study_id"], item["subject_id"], item["batch"], item["cache_row"]) != (
                    row.study_id, row.subject_id, row.batch, row.cache_row):
                raise ValueError("Measurement stream differs from the ordered validation teacher manifest")
            value = item["base"]["shared"]
            opportunity = item["base"]["shared_opportunity"]
            if (value.shape != (len(item["peaks"]), len(SHARED)) or opportunity.shape != value.shape
                    or opportunity.dtype != np.bool_):
                raise ValueError("Invalid aligned beat targets or opportunity flags")
            matrix.append(np.where(opportunity, value, np.nan))
            subject = patients.setdefault(row.subject_id, len(patients))
            patient_rows.append(np.full(len(value), subject, dtype=np.int32))
            n_records += 1
        if stream.read(1) or n_records != VAL_RECORDS:
            raise ValueError("Unexpected number of teacher records")
    values, subjects = np.concatenate(matrix), np.concatenate(patient_rows)
    scaling = {}
    for i, name in enumerate(SHARED):
        valid = np.isfinite(values[:, i])
        scale = fit_one(values[valid, i], subjects[valid], name in ANGLES)
        if not scale["nondegenerate"]:
            raise ValueError(f"Invalid teacher scale for {name}")
        scaling[name] = scale
    save_json(output / "axes_profile.json", dict(
        profile="A0_shared8_without_rel", shared_axes=list(SHARED), include_rel=False,
        protocol_sha256=protocol_hash, scaling={"shared": scaling}, fit_split="val",
        fit_records=n_records, fit_patients=len(patients), fit_manifest_sha256=sha(output / "teacher.csv"),
        fit_measurements_sha256=sha(targets)))


def prepare(args, out):
    protocol = json.loads((args.run / "protocol.json").read_text())
    if (protocol.get("arm"), protocol.get("tokenizer_variant"), protocol.get("input_mask")) != ("axes_a0", "A0", "none"):
        raise ValueError("Expected the original-split A0 eight-axis protocol")
    if (protocol["stages"]["teacher"]["official_manifest_sha256"] != VAL_SHA
            or protocol["stages"]["backbone"]["official_manifest_sha256"] != TRAIN_SHA
            or protocol["shared_axes"] != list(SHARED) or protocol["include_rel"] is not False):
        raise ValueError("Unexpected eight-axis settings or validation/training manifests")
    phase = args.data_root / "phase2"
    original = phase / "manifests/mimic"
    backbone = args.data_root / "continuous-a0/axes8-direct-full-v1/backbone.csv"
    if sha(original / "full_val.csv") != VAL_SHA or sha(original / "full_train.csv") != TRAIN_SHA:
        raise ValueError("Expected the original A0 validation and training manifests")
    table = pd.read_csv(original / "full_val.csv", dtype=SOURCE_DTYPES)
    ordered = hashlib.sha256(("\n".join(table.record_id) + "\n").encode()).hexdigest()
    if (len(table) != VAL_RECORDS or ordered != VAL_IDS_SHA or table.isna().any().any()
            or not table.source_row.equals(table.cache_row) or table.record_id.duplicated().any()
            or table.manifest_index.duplicated().any() or (table.manifest_index < 0).any()):
        raise ValueError("Unexpected validation record identities or offsets")
    reference = preparation_reference(args.reference_repo)
    cache = phase / "caches/full/MIMIC-IV_QRS"
    view = out / "val-cache"
    cache_identity = validation_cache(table, cache, view, reference)
    waveform.IO = waveform.upstream(reference)
    waveform.ARCHIVE = args.archive.resolve(strict=True)
    waveform.CACHE, waveform.ARRAYS, waveform.REPLICATES = view, {}, False
    index = waveform.waveform_index(waveform.IO, waveform.ARCHIVE)
    manifest = index.iloc[table.manifest_index.to_numpy()].reset_index(drop=True)
    if (not np.array_equal(manifest.study_id, table.record_id) or manifest.isna().any().any()
            or manifest.path.duplicated().any()):
        raise ValueError("Archive row identities differ from A0 validation records")
    for name in ("batch", "cache_row", "manifest_index"):
        manifest[name] = table[name].to_numpy()
    manifest = manifest[list(COLUMNS)]
    manifest_hash = publish_frame(manifest, out / "teacher.csv")
    if backbone.exists() and not (out / "backbone.csv").is_file():
        if sha(backbone) != BACKBONE_SHA:
            raise ValueError("Unexpected enriched A0 training manifest")
        link_source(out / "backbone.csv", backbone)
    if not (out / "backbone.csv").is_file():
        train = pd.read_csv(original / "full_train.csv", dtype=SOURCE_DTYPES, usecols=list(SOURCE_DTYPES))
        publish_frame(enrich(train, index), out / "backbone.csv")
    if sha(out / "backbone.csv") != BACKBONE_SHA:
        raise ValueError("Training manifest differs from the registered 720,031 records")
    protocol_hash = sha(args.run / "protocol.json")
    save_json(out / "manifests.json", dict(
        profile="A0", hashes={"teacher": manifest_hash, "backbone": BACKBONE_SHA},
        counts={"teacher": {"records": VAL_RECORDS}, "backbone": {"records": TRAIN_RECORDS}},
        official_val_sha256=VAL_SHA, official_train_sha256=TRAIN_SHA, teacher_records=VAL_RECORDS,
        teacher_manifest_sha256=manifest_hash, teacher_ordered_ids_sha256=ordered,
        protocol_sha256=protocol_hash, teacher_source_split="val", backbone_source_split="train",
        canonical_cache=str(cache.resolve(strict=True)), cache_summary_sha256=cache_identity))
    src = Path(__file__).resolve().parent
    code = [src / name for name in ("paper8_data.py", "direct8_prepare.py", "mimic_concepts.py",
                                     "continuous_data.py", "continuous_gates.py")]
    code += [reference / name for name in ("scripts/a0prime/datasets_io.py", "a0prime_tokenizer.py")]
    st = waveform.ARCHIVE.stat()
    identity = dict(
        source_split="val", official_manifest_sha256=VAL_SHA, manifest_sha256=manifest_hash,
        ordered_study_ids_sha256=ordered, protocol_sha256=protocol_hash, chunksize=256, smoke_records=16,
        archive=str(waveform.ARCHIVE), archive_bytes=st.st_size, archive_mtime_ns=st.st_mtime_ns,
        cache=str(view.resolve()), canonical_cache=str(cache.resolve(strict=True)),
        cache_summary_sha256=cache_identity, code_sha256={p.name: sha(p) for p in code})
    targets = out / "targets"
    targets.mkdir(exist_ok=True)
    rows = list(manifest.itertuples(index=False, name=None))
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        def measure(chunk):
            return pool.imap(compact_record, chunk, chunksize=8)

        if args.smoke_only:
            save_json(targets / "inputs.json", identity)
            chunks = targets / "chunks"
            chunks.mkdir(exist_ok=True)
            chunk, _ = publish_chunk(chunks, rows, 0, identity["smoke_records"], manifest_hash, measure)
            combine_gzip([chunk / "rows.pkl.gz"], targets / "smoke.pkl.gz")
            print("Ready for the A0 validation smoke", flush=True)
            return
        receipt = build_streams(targets, rows, identity, measure)
    if receipt["records"] != VAL_RECORDS or receipt["targets_sha256"] != sha(targets / "targets.pkl.gz"):
        raise ValueError("Incomplete validation measurement export")
    fit_profile(manifest, targets / "targets.pkl.gz", out, protocol_hash)
    print(f"Ready: {VAL_RECORDS:,} ordered original A0 validation targets and teacher-only scaling", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data-root", "archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-repo", type=Path, default=REFERENCE)
    parser.add_argument("--smoke-only", action="store_true", help="Prepare the first 16 measured records")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    out = args.run.resolve(strict=True) / "data"
    out.mkdir(exist_ok=True)
    with (out / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args, out)


if __name__ == "__main__":
    main()
