"""Measure the eight shared axes at A0prime_v2 validation beats and reuse the A0 validation scale."""
import argparse
import fcntl
import gzip
import json
import multiprocessing
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq import continuous_data as waveform
from axis_vq.direct8_prepare import COLUMNS, combine_gzip, publish_chunk
from axis_vq.mimic_concepts import SHARED_AXES, extract
from axis_vq.paper8_init import REFERENCE, preparation_reference
from axis_vq.paper8_data import BACKBONE_SHA, TRAIN_SHA, VAL_IDS_SHA, VAL_RECORDS, VAL_SHA, link_source
from axis_vq.prime8_data import SOURCE, prime_shard, verify_slots
from axis_vq.shared8_prepare import save_json, sha

TEACHER_SHA = "3981171bf15ffbb2276bf0c15b49ed950becbe88a1a1ff54e62c7a7314b34a72"
ARRAY_TAILS = {"record_ids": (), "record_indices": (), "data": (256, 96),
               "data_in_chans": (256,), "data_in_times": (256,), "word_starts": (256,), "own_mask": (256, 96)}


def read(path):
    return json.loads(path.read_text())


def prime_val_cache(manifest, cache, view, reference):
    sources = {name: sha(reference / name) for name in
               ("QRSTokenizer.py", "a0prime_tokenizer.py", "scripts/a0prime/datasets_io.py")}
    summaries, metadata = {}, {}
    for batch, group in manifest.groupby("batch", sort=False):
        root, summary = prime_shard(cache, batch)
        size = len(group)
        split = summary["splits"]["val"]
        if size != split["rows"] or split["failures"] or summary["receipt"]["recipe"]["sources"] != sources:
            raise ValueError(f"Validation shard or reference reader mismatch in {root}")
        links = view / root.name
        links.mkdir(parents=True, exist_ok=True)
        for name, tail in ARRAY_TAILS.items():
            source = root / f"val_{name}.npy"
            array = np.load(source, mmap_mode="r", allow_pickle=False)
            if array.shape != (size, *tail):
                raise ValueError(f"Unexpected v2 validation sidecar dimensions at {source}")
            if name == "own_mask" and array.dtype != np.uint8:
                raise ValueError("Expected binary uint8 ownership")
            if name == "data" and array.dtype != np.float32:
                raise ValueError("Expected float32 prime words")
            if name == "record_ids" and (not np.array_equal(array, group.study_id)
                                         or sha(source) != split["ids_sha256"]):
                raise ValueError("Prime validation IDs differ from the official order")
            if name == "record_indices" and not np.array_equal(array, group.manifest_index):
                raise ValueError("Prime validation indices differ from the official order")
            link_source(links / f"train_{name}.npy", source)
        if not np.array_equal(group.cache_row, np.arange(size)):
            raise ValueError("Enriched teacher manifest differs from v2 cache order")
        link_source(links / "cache_summary.json", root / "cache_summary.json")
        summaries[root.name] = sha(root / "cache_summary.json")
        metadata[root.name] = sha(root / "val_metadata.jsonl.gz")
    return summaries, metadata


class ValidationPeaks:
    """Check cached v2 peaks against every live word and its original binary ownership mask."""

    def __init__(self, cache):
        self.cache = cache
        self.batch = self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()

    def records(self, rows):
        from a0prime_tokenizer import beat_geometry

        for row in rows:
            study, _, _, batch, offset, _ = row
            if self.batch != batch:
                self.close()
                root = self.cache / f"batch_{batch}"
                self.batch, self.offset = batch, 0
                self.stream = gzip.open(root / "val_metadata.jsonl.gz", "rb")
                self.arrays = {name: np.load(root / f"val_{name}.npy", mmap_mode="r", allow_pickle=False)
                               for name in ("data_in_chans", "data_in_times", "word_starts", "own_mask")}
            if self.offset > offset:
                raise ValueError("Expected contiguous validation cache order")
            while self.offset < offset:
                if not self.stream.readline():
                    raise ValueError("Cached validation metadata ended unexpectedly")
                self.offset += 1
            meta = json.loads(self.stream.readline())
            self.offset += 1
            if meta["input_index"] != offset or meta["record_id"] != study or meta.get("error"):
                raise ValueError(f"Invalid cached v2 metadata in batch {batch} row {offset}")
            peaks = np.asarray(meta["qrs_indices"], dtype=np.int64)
            geom = beat_geometry(peaks, meta["n_samples"])
            if geom.tolist() != meta["geometry"]:
                raise ValueError("Prime validation beat geometry mismatch")
            channels, times, starts, own = (self.arrays[key][offset] for key in self.arrays)
            verify_slots(peaks, geom, channels, times, starts)
            live = min(len(peaks) * 12, len(channels))
            if live:
                src = geom[np.arange(live) % len(peaks)]
                sample = starts[:live, None] + np.arange(96)
                expected = (src[:, 2, None] <= sample) & (sample < src[:, 3, None])
                if not np.array_equal(own[:live], expected):
                    raise ValueError("Prime validation ownership does not match the live beat geometry")
            if np.any(own[live:]):
                raise ValueError("Owned samples in padded prime validation patches")
            yield row, peaks, meta["n_samples"]


def measure(job):
    row, peaks, samples = job
    study, subject, path, batch, offset, _ = row
    record = waveform.IO.Record("MIMIC-IV-ECG", study, "val", path, archive=str(waveform.ARCHIVE))
    signal = waveform.IO.load_record(record).data
    if signal.shape != (12, samples):
        raise ValueError("Waveform and validation cache lengths disagree")
    features = extract(signal, peaks)
    shared, opportunity = features["shared"], features["shared_opportunity"]
    return dict(study_id=study, subject_id=subject, batch=batch, cache_row=offset,
                peaks=peaks.astype(np.int16), base=dict(
                    shared=np.where(opportunity & np.isfinite(shared), shared, np.float32(np.nan)),
                    shared_opportunity=opportunity))


def shared_profile(out, a0, a0_protocol_sha):
    profile = a0 / "axes_profile.json"
    while not profile.is_file():
        time.sleep(15)
    fitted = read(profile)
    source = a0 / "targets" / "complete.json"
    measurements = a0 / "targets" / "targets.pkl.gz"
    measured = read(source)
    if (fitted["fit_split"] != "val" or fitted["fit_records"] != VAL_RECORDS
            or fitted["fit_manifest_sha256"] != TEACHER_SHA or fitted["protocol_sha256"] != a0_protocol_sha
            or fitted["include_rel"] is not False or fitted["shared_axes"] != list(SHARED_AXES)
            or measured["source"] != "A0_waveform_measurements" or measured["records"] != VAL_RECORDS
            or measured["manifest_sha256"] != TEACHER_SHA
            or measured["targets_sha256"] != fitted["fit_measurements_sha256"] or sha(measurements) != measured["targets_sha256"]):
        raise ValueError("Expected the completed shared teacher-validation A0 scaling profile")
    save_json(out / "profile_source.json", dict(axes_profile_sha256=sha(profile), fit_measurements_sha256=sha(measurements),
              source="A0", source_run=str(a0.parent), source_protocol_sha256=a0_protocol_sha,
              fit_split="val", fit_records=VAL_RECORDS, fit_manifest_sha256=TEACHER_SHA))
    link_source(out / "axes_profile.json", profile)


def prepare(args, out):
    a0 = args.a0_run.resolve(strict=True) / "data"
    protocol = args.run / "protocol.json"
    own = read(protocol)
    if Path(own["shared_axis_profile_from"]).resolve() != (a0 / "axes_profile.json").resolve():
        raise ValueError("The v2 protocol points to a different A0 scaling run")
    official = args.data_root / "phase2/manifests/mimic"
    a0_protocol_sha = sha(a0.parent / "protocol.json")
    base = read(a0 / "manifests.json")
    if (own["arm"] != "axes_v2" or own["tokenizer_variant"] != "A0prime_v2" or own["input_mask"] != "own"
            or own["include_rel"] is not False or own["shared_axes"] != list(SHARED_AXES)
            or own["stages"]["teacher"]["official_manifest_sha256"] != VAL_SHA
            or own["stages"]["backbone"]["official_manifest_sha256"] != TRAIN_SHA
            or sha(official / "full_val.csv") != VAL_SHA or sha(official / "full_train.csv") != TRAIN_SHA
            or base["protocol_sha256"] != a0_protocol_sha or base["teacher_ordered_ids_sha256"] != VAL_IDS_SHA
            or base["hashes"] != {"teacher": TEACHER_SHA, "backbone": BACKBONE_SHA}):
        raise ValueError("Unexpected protocols or original validation/train split")
    for name, expected in (("teacher", TEACHER_SHA), ("backbone", BACKBONE_SHA)):
        source = a0 / f"{name}.csv"
        if sha(source) != expected:
            raise ValueError(f"Unexpected {name} manifest content")
        link_source(out / source.name, source)
    manifest = pd.read_csv(out / "teacher.csv", dtype={"study_id": str, "subject_id": str, "path": str})
    rows = list(manifest[list(COLUMNS)].itertuples(index=False, name=None))
    if len(rows) != VAL_RECORDS:
        raise ValueError("Expected the full 80,004-record validation partition")
    ref = preparation_reference(args.reference_repo)
    cache = (args.data_root / "phase2/caches/full/MIMIC-IV_QRS_A0prime_v2").resolve(strict=True)
    view = out / "val-cache"
    cache_identity, metadata = prime_val_cache(manifest, cache, view, ref)
    save_json(out / "manifests.json", dict(base, profile="A0prime_v2", protocol_sha256=sha(protocol),
              canonical_cache=str(cache), cache_summary_sha256=cache_identity,
              shared_profile_source_protocol_sha256=a0_protocol_sha, shared_profile_source_run=str(a0.parent)))
    waveform.IO = waveform.upstream(ref)
    waveform.ARCHIVE = args.archive.resolve(strict=True)
    arch = waveform.ARCHIVE.stat()
    code = [Path(__file__).with_name(p) for p in ("paper8_v2_data.py", "prime8_data.py", "mimic_concepts.py",
                                                   "direct8_prepare.py", "continuous_data.py", "paper8_data.py")]
    code.extend(ref / name for name in ("a0prime_tokenizer.py", "scripts/a0prime/datasets_io.py"))
    targets = out / "targets"
    targets.mkdir(exist_ok=True)
    chunks = targets / "chunks"
    chunks.mkdir(exist_ok=True)
    inputs = targets / "inputs.json"
    identity = dict(source=SOURCE, source_split="val", official_manifest_sha256=VAL_SHA, manifest_sha256=TEACHER_SHA,
                    ordered_study_ids_sha256=VAL_IDS_SHA, protocol_sha256=sha(protocol), chunksize=256, smoke_records=16,
                    cache=str(view.resolve()), canonical_cache=str(cache), cache_summary_sha256=cache_identity,
                    validation_metadata_sha256=metadata, archive=str(waveform.ARCHIVE), archive_bytes=arch.st_size,
                    archive_mtime_ns=arch.st_mtime_ns, code_sha256={p.name: sha(p) for p in code})
    save_json(inputs, identity)
    proof = dict(source=SOURCE, source_split="val", manifest_sha256=TEACHER_SHA,
                 ordered_study_ids_sha256=VAL_IDS_SHA, include_rel=False, shared_axes=list(SHARED_AXES),
                 inputs_sha256=sha(inputs), smoke_records=16)
    waveform.IO._zip(waveform.ARCHIVE)
    with ExitStack() as stack:
        pool = stack.enter_context(multiprocessing.get_context("fork").Pool(args.workers))
        reader = ValidationPeaks(cache)
        stack.callback(reader.close)
        paths, beats = [], 0
        counts = np.zeros(len(SHARED_AXES), dtype=np.int64)
        spans = [(0, 16)] + [(i, min(i+256, len(rows))) for i in range(16, len(rows), 256)]
        for start, stop in spans:
            chunk, info = publish_chunk(chunks, rows, start, stop, TEACHER_SHA,
                                        lambda subset: pool.imap(measure, reader.records(subset), chunksize=8))
            paths.append(chunk / "rows.pkl.gz")
            beats += info["beats"]
            counts += info["valid_counts"]
            if start == 0:
                proof["smoke_sha256"] = combine_gzip(paths, targets / "smoke.pkl.gz")
                save_json(targets / "smoke.json", proof)
                if args.smoke_only:
                    print("Ready for the v2 validation smoke", flush=True)
                    return
            print(f"Validated v2 validation targets {stop}/{len(rows)}", flush=True)
    target_sha = combine_gzip(paths, targets / "targets.pkl.gz")
    save_json(targets / "complete.json", dict(**proof, targets_sha256=target_sha, records=len(rows), beats=beats,
              valid_beats_per_axis=dict(zip(SHARED_AXES, counts.tolist()))))
    print("All v2 targets published. Binding the shared A0 teacher-validation scaling profile.", flush=True)
    shared_profile(out, a0, a0_protocol_sha)
    print("Ready for v2 teacher training", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "data-root", "archive", "a0-run"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reference-repo", type=Path, default=REFERENCE)
    parser.add_argument("--smoke-only", action="store_true", help="Prepare the first 16 measured v2 records")
    parser.add_argument("--workers", type=int, default=4)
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
