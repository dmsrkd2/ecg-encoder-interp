"""Full matched 720,031-study inputs and waveform targets for two-stage axis training."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq import continuous_data as data
from axis_vq.continuous_train import TrainingRecords
from axis_vq.direct8_full_manifest import TRAIN_RECORDS, TRAIN_SHA
from axis_vq.direct8_prepare import combine_gzip, manifest_rows, publish_chunk, save_json
from axis_vq.mimic_concepts import SHARED_AXES
from axis_vq.prime8_data import SOURCE, PeakReader, PrimeTrainingRecords, measure_record, prime_shard


FULL_MANIFEST = "5594be9ace2fa06eda0308a54f656b1d53e482d7cec32f3ee23ee6c21fdb5ff5"
ORDERED_IDS = "f879bc9d23a5ccf0be5c01a61d2f5b789ef20074d6eab0c403db94b104da1ce6"
A0_TARGETS = "ceabbe1ebfdd01629429675c4bc6dc1f6f6bfbcd619f6db3d890f699a6ed6858"
A0_SMOKE = "52ddc6f87bc4d42391780819bfa2f58e7831806f584a6cbb7c02c2bd684e4c62"


def verify_full_manifest(manifest):
    manifest = Path(manifest)
    reference = manifest.parent / "full_train.csv"
    receipt = json.loads((manifest.parent / "manifests.json").read_text())
    if (data.digest(manifest) != FULL_MANIFEST or data.digest(reference) != TRAIN_SHA
            or receipt["hashes"]["backbone"] != FULL_MANIFEST or receipt["source_train_sha256"] != TRAIN_SHA
            or receipt["counts"]["backbone"]["records"] != TRAIN_RECORDS or receipt["ordered_study_ids_sha256"] != ORDERED_IDS):
        raise ValueError("Expected historical full_train.csv and its exact enriched 720031-study manifest")
    fields = ["manifest_index", "batch", "cache_row"]
    selected = pd.read_csv(manifest, chunksize=32768, dtype={"study_id": str}, usecols=["study_id", *fields])
    official = pd.read_csv(reference, chunksize=32768, dtype={"record_id": str}, usecols=["record_id", "source_row", *fields])
    ordered, count = hashlib.sha256(), 0
    with selected, official:
        for chunk, base in zip_longest(selected, official):
            if (chunk is None or base is None or not chunk.study_id.equals(base.record_id)
                    or not chunk[fields].equals(base[fields]) or not chunk.cache_row.equals(base.source_row)):
                raise ValueError("Full input IDs, ordering or cache locations disagree with full_train.csv")
            ordered.update(("\n".join(chunk.study_id) + "\n").encode())
            count += len(chunk)
    if count != TRAIN_RECORDS or ordered.hexdigest() != ORDERED_IDS:
        raise ValueError("Unexpected record count or ID order")
    return receipt


def verify_measurements(path, variant, smoke, records):
    path = Path(path)
    full = path.name == "targets.pkl.gz"
    if not full and (not smoke or path.name != "smoke.pkl.gz"):
        raise ValueError("Expected smoke.pkl.gz or the full targets.pkl.gz measurement stream")
    receipt_path = path.parent / "complete.json"
    if variant == "A0prime_v2" and not full:
        receipt_path = path.parent / "smoke.json"
    receipt = json.loads(receipt_path.read_text())
    source = "A0_waveform_measurements" if variant == "A0" else SOURCE
    if (receipt["source"] != source or receipt["include_rel"] is not False
            or receipt["shared_axes"] != list(SHARED_AXES) or receipt["manifest_sha256"] != FULL_MANIFEST):
        raise ValueError("Wrong tokenization, axes or cohort in the measurement receipt")
    if full and receipt["records"] != TRAIN_RECORDS:
        raise ValueError("Incomplete full target set")
    if not full and receipt["smoke_records"] < records:
        raise ValueError("Smoke stream has fewer records than requested")
    digest = data.digest(path)
    if receipt["targets_sha256" if full else "smoke_sha256"] != digest:
        raise ValueError("Target stream content differs from receipt")
    if variant == "A0" and digest != (A0_TARGETS if full else A0_SMOKE):
        raise ValueError("A0 must use the original measured targets")
    return receipt


class MatchedTrainingRecords(PrimeTrainingRecords):
    """Native A0 packs; clean v2 packs with the ownership mask as a final extra field."""
    def __init__(self, args, axes, variant):
        if variant not in ("A0", "A0prime_v2") or args.stage not in ("teacher", "backbone"):
            raise ValueError("Specify an A0 or A0prime_v2 teacher or backbone")
        if list(axes) != list(SHARED_AXES) or not args.without_rel:
            raise ValueError("Matched run requires exactly the fixed eight shared axes")
        self.variant = variant
        verify_full_manifest(args.manifest)
        if args.stage == "teacher":
            verify_measurements(args.measurements, variant, args.budget == "smoke", args.smoke_records)
        # The old PrimeTrainingRecords constructor requires the smaller, disjoint
        # teacher/backbone manifests. This matched design uses the same full corpus in both.
        TrainingRecords.__init__(self, args, axes)
        if args.budget == "full" and (len(self) != TRAIN_RECORDS or self.cache.record_ids_sha256 != ORDERED_IDS):
            raise ValueError("Incomplete or reordered full dataset")
        table = pd.read_csv(self.cache.manifest, dtype={"record_id": str})
        self.mask_paths, self.masks = {}, {}
        for batch, group in table.groupby("batch", sort=False):
            folder = Path(args.cache) / f"batch_{batch}"
            summary = json.loads((folder / "cache_summary.json").read_text())
            if summary["variant"] != variant or summary["receipt"]["recipe"]["variant"] != variant:
                raise ValueError(f"Wrong cached tokenizer in {folder}")
            ids = np.load(folder / "train_record_ids.npy", mmap_mode="r", allow_pickle=False)
            if (len(ids) != summary["splits"]["train"]["rows"]
                    or not np.array_equal(ids[group.source_row.to_numpy()], group.record_id.to_numpy())):
                raise ValueError(f"Cache identity disagrees with selected full-corpus rows in {folder}")
            if variant == "A0prime_v2":
                prime_shard(args.cache, batch)
                path = folder / "train_own_mask.npy"
                masks = np.load(path, mmap_mode="r", allow_pickle=False)
                if masks.dtype != np.uint8 or masks.shape != (len(ids), 256, 96):
                    raise ValueError(f"Invalid own-mask sidecar at {path}")
                self.mask_paths[int(batch)] = path

    def __getitem__(self, i):
        if self.variant == "A0prime_v2":
            return super().__getitem__(i)
        return TrainingRecords.__getitem__(self, i)


def input_identity(args, repo, archive, rows):
    src = Path(__file__).resolve()
    files = [src, src.with_name("prime8_data.py"), src.with_name("direct8_prepare.py"),
             src.with_name("mimic_concepts.py"), src.with_name("continuous_data.py"),
             repo / "scripts/a0prime/datasets_io.py", repo / "a0prime_tokenizer.py"]
    hashes = {p.name: data.digest(p) for p in files}
    shards = {}
    for batch in sorted({row[3] for row in rows}):
        folder, info = prime_shard(args.cache, batch)
        for name in ("scripts/a0prime/datasets_io.py", "a0prime_tokenizer.py"):
            if hashes[Path(name).name] != info["receipt"]["recipe"]["sources"][name]:
                raise ValueError(f"Reference code differs from the prime cache recipe: {name}")
        meta = (folder / "train_metadata.jsonl.gz").stat()
        shards[str(batch)] = dict(summary_sha256=data.digest(folder / "cache_summary.json"),
                                  metadata_bytes=meta.st_size, metadata_mtime_ns=meta.st_mtime_ns)
    st = archive.stat()
    return dict(source=SOURCE, manifest_sha256=FULL_MANIFEST, ordered_study_ids_sha256=ORDERED_IDS,
                cache=str(args.cache.resolve(strict=True)), shards=shards, code_sha256=hashes,
                archive=str(archive), archive_mtime_ns=st.st_mtime_ns, archive_bytes=st.st_size,
                chunksize=args.chunksize, smoke_records=args.smoke_records)


def prepare(args):
    verify_full_manifest(args.manifest)
    rows = manifest_rows(args.manifest, FULL_MANIFEST)
    repo, archive = args.reference_repo.resolve(strict=True), args.archive.resolve(strict=True)
    data.IO = data.upstream(repo)
    data.ARCHIVE = archive
    identity = input_identity(args, repo, archive, rows)
    inputs = args.out / "inputs.json"
    if inputs.exists() and json.loads(inputs.read_text()) != identity:
        raise ValueError("Existing output belongs to different inputs or settings")
    save_json(inputs, identity)
    folder = args.out / "chunks"
    folder.mkdir(exist_ok=True)
    first = min(args.smoke_records, len(rows))
    spans = [(0, first)]
    if not args.smoke_only:
        spans.extend((start, min(start+args.chunksize, len(rows))) for start in range(first, len(rows), args.chunksize))
    proof = dict(source=SOURCE, manifest_sha256=FULL_MANIFEST, ordered_study_ids_sha256=ORDERED_IDS,
                 include_rel=False, shared_axes=list(SHARED_AXES), inputs_sha256=data.digest(inputs), smoke_records=first)
    paths, beats = [], 0
    counts = np.zeros(len(SHARED_AXES), dtype=np.int64)
    with ExitStack() as stack:
        reader = PeakReader(args.cache)
        stack.callback(reader.close)
        pool = None

        def map_rows(batch):
            nonlocal pool
            if pool is None:
                data.IO._zip(archive)
                pool = stack.enter_context(mp.get_context("fork").Pool(args.workers))
            # Manifest order is cache order. Keep the gzip cursor open across chunks;
            # feed compact peaks to raw-waveform workers without retaining the metadata.
            return pool.imap(measure_record, reader.records(batch),
                             chunksize=min(8, max(1, len(batch)//args.workers)))

        for start, stop in spans:
            chunk, info = publish_chunk(folder, rows, start, stop, FULL_MANIFEST, map_rows)
            paths.append(chunk / "rows.pkl.gz")
            beats += info["beats"]
            counts += info["valid_counts"]
            if start == 0:
                proof["smoke_sha256"] = combine_gzip(paths, args.out / "smoke.pkl.gz")
                save_json(args.out / "smoke.json", proof)
            print(f"Validated full-cohort v2 targets {stop}/{len(rows)}", flush=True)
    if not args.smoke_only:
        digest = combine_gzip(paths, args.out / "targets.pkl.gz")
        save_json(args.out / "complete.json", dict(**proof, records=len(rows), beats=beats, targets_sha256=digest,
                                                  valid_beats_per_axis=dict(zip(SHARED_AXES, counts.tolist()))))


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
