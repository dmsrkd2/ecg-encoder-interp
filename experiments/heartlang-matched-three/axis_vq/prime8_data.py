"""Eight direct waveform targets at cached A0prime_v2 beats, with their continuous input and own-mask sidecars."""
import argparse
import fcntl
import gzip
import json
import multiprocessing as mp
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from axis_vq import continuous_data as data
from axis_vq.continuous_train import TrainingRecords
from axis_vq.direct8_prepare import COLUMNS, combine_gzip, publish_chunk, save_json
from axis_vq.mimic_concepts import SHARED_AXES, extract


SOURCE = "A0prime_v2_waveform_measurements"


# Frozen patient cohorts used by the historical measured teacher and masked backbone.
MANIFEST_HASHES = {
    "fit": "4be4f8a1cd3efa01d8b09141ec6d6a1be18bcffc1488573570dba4874af41268",
    "teacher": "bad9529e754845e7e5d713ca0d661b9c31dab0debd9d9e8774a7def58b9cb8f2",
    "backbone": "9fa482e545020d99922f874e3aaba4ea48c3030f83148749641200ee84ae978f",
}
COUNTS = {"fit": 16000, "teacher": 80004, "backbone": 124998}


def checked_manifest(path, name):
    receipt = json.loads((path.parent / "manifests.json").read_text())
    digest = data.digest(path)
    if (digest != MANIFEST_HASHES[name] or digest != receipt["hashes"][name]
            or receipt["counts"][name]["records"] != COUNTS[name]):
        raise ValueError(f"Expected the historical {name} cohort and the matching manifest receipt")
    return digest


def teacher_rows(manifest):
    # Validate fit membership, patient disjointness and row ordering before any training.
    teacher_hash = checked_manifest(manifest, "teacher")
    fit = manifest.parent / "fit.csv"
    backbone = manifest.parent / "backbone.csv"
    checked_manifest(fit, "fit")
    checked_manifest(backbone, "backbone")
    dtype = {"study_id": str, "subject_id": str, "path": str}
    teacher = pd.read_csv(manifest, usecols=COLUMNS, dtype=dtype)
    calibration = pd.read_csv(fit, usecols=COLUMNS, dtype=dtype)
    held_out = pd.read_csv(backbone, usecols=["study_id", "subject_id"], dtype=dtype)
    if (teacher.isna().any().any() or teacher.study_id.duplicated().any()
            or teacher.duplicated(["batch", "cache_row"]).any() or teacher.manifest_index.duplicated().any()
            or not calibration.equals(teacher.iloc[:len(calibration)])
            or not set(teacher.subject_id).isdisjoint(held_out.subject_id)
            or not set(teacher.study_id).isdisjoint(held_out.study_id)):
        raise ValueError("Invalid eight-axis teacher, fit, or patient-disjoint backbone cohort")
    return teacher_hash, list(teacher[list(COLUMNS)].itertuples(index=False, name=None))



def prime_shard(cache, batch):
    root = Path(cache) / f"batch_{batch}"
    summary = json.loads((root / "cache_summary.json").read_text())
    recipe = summary["receipt"]["recipe"]
    if (summary["variant"] != "A0prime_v2" or recipe["variant"] != "A0prime_v2"
            or (recipe["fs"], recipe["token_len"], recipe["max_len"]) != (100, 96, 256)
            or recipe["used_channels"] != list(range(12))):
        raise ValueError(f"Expected the 12-lead A0prime_v2 cache at {root}")
    return root, summary


class PrimeTrainingRecords(TrainingRecords):
    """Return clean prime words and ownership separately for the two training stages."""
    def __init__(self, args, axes):
        name = args.stage
        if name == "teacher" and args.budget == "smoke" and args.manifest.name == "fit.csv":
            name = "fit"
        checked_manifest(args.manifest, name)
        super().__init__(args, axes)
        table = pd.read_csv(self.cache.manifest, dtype={"record_id": str})
        self.mask_paths = {}
        self.masks = {}
        for batch, group in table.groupby("batch", sort=False):
            root, summary = prime_shard(args.cache, batch)
            record_ids = np.load(root / "train_record_ids.npy", mmap_mode="r", allow_pickle=False)
            if not np.array_equal(record_ids[group.source_row.to_numpy()], group.record_id.to_numpy()):
                raise ValueError(f"A0prime_v2 study IDs disagree with manifest in {root}")
            mask_path = root / "train_own_mask.npy"
            mask = np.load(mask_path, mmap_mode="r", allow_pickle=False)
            if (mask.shape != (len(record_ids), 256, 96) or mask.dtype != np.uint8
                    or len(mask) != summary["splits"]["train"]["rows"]):
                raise ValueError(f"Wrong ownership mask dimensions or dtype in {root}")
            self.mask_paths[int(batch)] = mask_path

    def __getitem__(self, i):
        wave, *rest = super().__getitem__(i)
        batch = int(self.cache.batches[i])
        if batch not in self.masks:
            self.masks[batch] = np.load(self.mask_paths[batch], mmap_mode="c", allow_pickle=False)
        own = self.masks[batch][self.cache.rows[i]]
        if own.max() > 1 or not np.array_equal(own.any(axis=1), rest[0].numpy() != 0):
            raise ValueError("Cached A0prime_v2 mask must be binary, supported on exactly the live words")
        return (wave, *rest, torch.from_numpy(own))


def verify_slots(peaks, geom, channels, times, starts):
    """Validate exact emitted coordinates on every live patch, including truncated leads."""
    live = min(len(peaks) * 12, len(channels))
    slot = np.arange(live)
    beat = slot % max(len(peaks), 1)
    if (not np.array_equal(channels[:live], slot // max(len(peaks), 1) + 1)
            or not np.array_equal(times[:live], peaks[beat] // 100 + 1)
            or not np.array_equal(starts[:live], geom[beat, 2] - geom[beat, 4])
            or np.any(channels[live:]) or np.any(times[live:]) or np.any(starts[live:] != -1)):
        raise ValueError("Prime peak coordinates do not match cached live/padded patch geometry")


class PeakReader:
    """Read metadata in cache order; resume can skip previously validated chunks."""
    def __init__(self, cache):
        self.cache = cache
        self.batch = self.stream = None

    def close(self):
        if self.stream is not None:
            self.stream.close()

    def records(self, rows):
        from a0prime_tokenizer import beat_geometry
        for row in rows:
            study, _, _, batch, offset, manifest_index = row
            if self.batch != batch:
                self.close()
                root, summary = prime_shard(self.cache, batch)
                self.batch, self.cursor = batch, 0
                self.stream = gzip.open(root / "train_metadata.jsonl.gz", "rb")
                self.arrays = {name: np.load(root / f"train_{name}.npy", mmap_mode="r", allow_pickle=False)
                               for name in ("record_ids", "record_indices", "data_in_chans", "data_in_times", "word_starts")}
                if len(self.arrays["record_ids"]) != summary["splits"]["train"]["rows"]:
                    raise ValueError(f"Incorrect train cache size at {root}")
            if self.cursor > offset:
                raise ValueError("Target manifest must follow numeric cache row order")
            while self.cursor < offset:
                if not self.stream.readline():
                    raise ValueError("Cached v2 metadata ended before the requested row")
                self.cursor += 1
            meta = json.loads(self.stream.readline())
            self.cursor += 1
            if (meta["record_id"] != study or meta["input_index"] != offset
                    or self.arrays["record_ids"][offset] != study
                    or self.arrays["record_indices"][offset] != manifest_index):
                raise ValueError(f"Misaligned cached A0prime_v2 metadata at batch {batch}, row {offset}")
            peaks = np.asarray(meta["qrs_indices"], dtype=np.int64)
            if meta.get("error"):
                raise ValueError(f"Upstream A0prime_v2 cache error at {study}: {meta['error']}")
            geom = beat_geometry(peaks, meta["n_samples"])
            if geom.tolist() != meta["geometry"]:
                raise ValueError(f"Inconsistent prime geometry for study {study}")
            verify_slots(peaks, geom, *(self.arrays[n][offset] for n in ("data_in_chans", "data_in_times", "word_starts")))
            yield row, peaks, meta["n_samples"]


def measure_record(job):
    row, peaks, samples = job
    study, subject, path, batch, offset, _ = row
    spec = data.IO.Record("MIMIC-IV-ECG", study, "train", path, archive=str(data.ARCHIVE))
    signal = data.IO.load_record(spec).data
    if signal.shape != (12, samples):
        raise ValueError(f"Raw signal and prime metadata lengths differ for {study}")
    values = extract(signal, peaks)
    shared, opportunity = values["shared"], values["shared_opportunity"]
    return dict(study_id=study, subject_id=subject, batch=batch, cache_row=offset, peaks=peaks.astype(np.int16),
                base=dict(shared=np.where(opportunity & np.isfinite(shared), shared, np.float32(np.nan)),
                          shared_opportunity=opportunity))


def shard_peaks(job):
    cache, rows = job
    reader = PeakReader(cache)
    try:
        return {row[0]: (peaks, n) for row, peaks, n in reader.records(sorted(rows, key=lambda r: r[4]))}
    finally:
        reader.close()


def index_peaks(rows, cache, workers):
    # Teacher order is randomized across shards. Scan each gzip file once in
    # ascending cache-row order, then join measurements back by unique study ID.
    by_shard = defaultdict(list)
    for row in rows:
        by_shard[row[3]].append(row)
    with mp.get_context("fork").Pool(min(len(by_shard), workers)) as pool:
        pieces = pool.map(shard_peaks, [(cache, batch) for batch in by_shard.values()])
    peaks = {study: value for piece in pieces for study, value in piece.items()}
    if len(peaks) != len(rows):
        raise ValueError("Missing or repeated teacher study during peak indexing")
    return peaks


def prepare(args):
    manifest_hash, rows = teacher_rows(args.manifest)
    src = Path(__file__).resolve()
    repo, archive = args.reference_repo.resolve(strict=True), args.archive.resolve(strict=True)
    data.IO = data.upstream(repo)
    data.ARCHIVE = archive
    stat = archive.stat()
    files = [src, src.with_name("direct8_prepare.py"), src.with_name("mimic_concepts.py"),
             src.with_name("continuous_data.py"), repo / "scripts/a0prime/datasets_io.py", repo / "a0prime_tokenizer.py"]
    batches = sorted({r[3] for r in rows})
    cache_identity = {}
    for batch in batches:
        root, summary = prime_shard(args.cache, batch)
        for name in ("scripts/a0prime/datasets_io.py", "a0prime_tokenizer.py"):
            if data.digest(repo / name) != summary["receipt"]["recipe"]["sources"][name]:
                raise ValueError(f"Reference reader differs from recipe: {name}")
        metadata = root / "train_metadata.jsonl.gz"
        cache_identity[str(batch)] = dict(summary_sha256=data.digest(root / "cache_summary.json"),
                                         metadata_bytes=metadata.stat().st_size, metadata_mtime_ns=metadata.stat().st_mtime_ns)
    identity = dict(source=SOURCE, manifest_sha256=manifest_hash, chunksize=args.chunksize, smoke_records=args.smoke_records,
                    cache=str(args.cache.resolve(strict=True)), cache_shards=cache_identity,
                    archive=str(archive), archive_bytes=stat.st_size, archive_mtime_ns=stat.st_mtime_ns,
                    code_sha256={p.name: data.digest(p) for p in files})
    inputs = args.out / "inputs.json"
    if inputs.exists() and json.loads(inputs.read_text()) != identity:
        raise ValueError("Existing targets use different sources or configuration")
    save_json(inputs, identity)
    folder = args.out / "chunks"
    folder.mkdir(exist_ok=True)
    first = min(len(rows), args.smoke_records)
    spans = [(0, first)]
    if not args.smoke_only:
        spans.extend((i, min(len(rows), i + args.chunksize)) for i in range(first, len(rows), args.chunksize))
    paths = []
    beats = 0
    valid = np.zeros(len(SHARED_AXES), dtype=np.int64)
    with ExitStack() as stack:
        pool = None
        peaks = None

        def map_rows(batch):
            nonlocal pool, peaks
            if pool is None:
                wanted = rows[:first] if args.smoke_only else rows
                peaks = index_peaks(wanted, args.cache, args.workers)
                data.IO._zip(archive)
                pool = stack.enter_context(mp.get_context("fork").Pool(args.workers))
            jobs = ((row, *peaks[row[0]]) for row in batch)
            return pool.imap(measure_record, jobs, chunksize=min(8, max(1, len(batch) // args.workers)))

        for begin, end in spans:
            chunk, info = publish_chunk(folder, rows, begin, end, manifest_hash, map_rows)
            paths.append(chunk / "rows.pkl.gz")
            beats += info["beats"]
            valid += info["valid_counts"]
            if begin == 0:
                combine_gzip(paths, args.out / "smoke.pkl.gz")
            print(f"Validated A0prime_v2 targets {end}/{len(rows)}", flush=True)
    if not args.smoke_only:
        digest = combine_gzip(paths, args.out / "targets.pkl.gz")
        complete = dict(source=SOURCE, include_rel=False, shared_axes=list(SHARED_AXES), manifest_sha256=manifest_hash,
                        targets_sha256=digest, records=len(rows), beats=beats, valid_beats_per_axis=dict(zip(SHARED_AXES, valid.tolist())),
                        inputs_sha256=data.digest(inputs), smoke_sha256=data.digest(args.out / "smoke.pkl.gz"), smoke_records=first)
        save_json(args.out / "complete.json", complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache", "reference-repo", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunksize", type=int, default=512)
    parser.add_argument("--smoke-records", type=int, default=16)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.chunksize, args.smoke_records) < 1:
        parser.error("workers, chunksize and smoke-records must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args)


if __name__ == "__main__":
    main()
