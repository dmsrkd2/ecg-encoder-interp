"""Measure original-A0 waveform targets for the fixed eight-coordinate backbone run."""
import argparse
import fcntl
import gzip
import hashlib
import json
import multiprocessing as mp
import pickle
import shutil
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pandas as pd

from axis_vq import continuous_data as data
from axis_vq.mimic_concepts import SHARED_AXES


COLUMNS = ("study_id", "subject_id", "path", "batch", "cache_row", "manifest_index")


def compact_record(row):
    item = data.do_record(row)
    base = item["base"]
    values = np.asarray(base["shared"], dtype=np.float32)
    opportunity = np.asarray(base["shared_opportunity"])
    if (values.shape != (len(item["peaks"]), len(SHARED_AXES))
            or opportunity.shape != values.shape or opportunity.dtype != np.bool_):
        raise ValueError(f"Unexpected measured target schema for {row[0]}")
    return dict(study_id=item["study_id"], subject_id=item["subject_id"], batch=item["batch"],
                cache_row=item["cache_row"], peaks=item["peaks"],
                base=dict(shared=np.where(opportunity & np.isfinite(values), values, np.float32(np.nan)),
                          shared_opportunity=opportunity))


def manifest_rows(path, manifest_hash):
    # Compare against the original, patient-disjoint MIMIC train backbone manifest.
    receipt = json.loads((path.parent / "manifests.json").read_text())
    if receipt["hashes"]["backbone"] != manifest_hash:
        raise ValueError("Input manifest does not match the registered backbone split")
    frame = pd.read_csv(path, usecols=COLUMNS, dtype={"study_id": str, "subject_id": str, "path": str})
    if (len(frame) != receipt["counts"]["backbone"]["records"] or frame.empty
            or frame.isna().any().any() or frame.study_id.duplicated().any()
            or frame.manifest_index.duplicated().any() or frame.duplicated(["batch", "cache_row"]).any()):
        raise ValueError("Backbone manifest has missing, duplicate or unexpected records")
    return list(frame[list(COLUMNS)].itertuples(index=False, name=None))


def save_json(path, content):
    temp = path.with_suffix(".json.partial")
    temp.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def publish_chunk(folder, rows, begin, end, manifest_hash, map_rows):
    chunk = folder / f"{begin:07d}-{end:07d}"
    ids = hashlib.sha256("\n".join(str(r[0]) for r in rows[begin:end]).encode()).hexdigest()
    bound = dict(begin=begin, end=end, manifest_sha256=manifest_hash, ordered_ids_sha256=ids)
    if chunk.exists():
        info = json.loads((chunk / "chunk.json").read_text())
        if (any(info.get(k) != v for k, v in bound.items()) or
                data.digest(chunk / "rows.pkl.gz") != info["sha256"]):
            raise ValueError(f"Published chunk failed manifest or integrity verification: {chunk.name}")
        return chunk, info

    # Publishing the directory commits the data and its digest together. A killed
    # worker can leave a partial directory, whose files a retry can safely replace.
    pending = chunk.with_suffix(".partial")
    pending.mkdir(exist_ok=True)
    target = pending / "rows.pkl.gz"
    counts = np.zeros(len(SHARED_AXES), dtype=np.int64)
    beats = 0
    with target.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb",
                                                  compresslevel=1, mtime=0) as stream:
        for row, item in zip_longest(rows[begin:end], map_rows(rows[begin:end])):
            if row is None or item is None:
                raise ValueError(f"Unexpected measurement count for chunk {begin}:{end}")
            if (item["study_id"], item["subject_id"], item["batch"], item["cache_row"]) != (
                    row[0], row[1], row[3], row[4]):
                raise ValueError(f"Target and manifest identities disagree at {row[0]}")
            counts += np.isfinite(item["base"]["shared"]).sum(axis=0)
            beats += len(item["peaks"])
            pickle.dump(item, stream, protocol=4)
    info = dict(**bound, sha256=data.digest(target), valid_counts=counts.tolist(), beats=beats)
    save_json(pending / "chunk.json", info)
    pending.rename(chunk)
    return chunk, info


def combine_gzip(paths, destination):
    # gzip.GzipFile transparently reads concatenated members as one pickle stream.
    # Match existing publications by content even if the final receipt was interrupted.
    if destination.exists():
        expected = hashlib.sha256()
        for path in paths:
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    expected.update(block)
        if expected.hexdigest() != data.digest(destination):
            raise ValueError(f"Existing {destination.name} differs from validated chunks")
        return expected.hexdigest()
    tmp = destination.with_suffix(".partial")
    with tmp.open("wb") as output:
        for path in paths:
            with path.open("rb") as src:
                shutil.copyfileobj(src, output, length=1 << 20)
    sha256 = data.digest(tmp)
    tmp.replace(destination)
    return sha256


def build_streams(out, rows, identity, map_rows):
    validated = out / "inputs.json"
    if validated.exists():
        if json.loads(validated.read_text()) != identity:
            raise ValueError("Target directory belongs to a different manifest, source or chunk configuration")
    else:
        save_json(validated, identity)
    folder = out / "chunks"
    folder.mkdir(exist_ok=True)
    count = len(rows)
    first = min(count, identity["smoke_records"])
    spans = [(0, first)] + [(s, min(s + identity["chunksize"], count))
                             for s in range(first, count, identity["chunksize"])]
    paths = []
    beats = 0
    valid = np.zeros(len(SHARED_AXES), dtype=np.int64)
    for start, stop in spans:
        chunk, info = publish_chunk(folder, rows, start, stop, identity["manifest_sha256"], map_rows)
        paths.append(chunk / "rows.pkl.gz")
        beats += info["beats"]
        valid += info["valid_counts"]
        if start == 0:
            combine_gzip(paths, out / "smoke.pkl.gz")
        print(f"Validated original-A0 targets {stop}/{count}", flush=True)
    sha256 = combine_gzip(paths, out / "targets.pkl.gz")
    complete = dict(source="A0_waveform_measurements", include_rel=False, shared_axes=list(SHARED_AXES),
                    manifest_sha256=identity["manifest_sha256"], targets_sha256=sha256, records=count,
                    beats=beats, valid_beats_per_axis=dict(zip(SHARED_AXES, valid.tolist())),
                    inputs_sha256=data.digest(validated), smoke_sha256=data.digest(out / "smoke.pkl.gz"),
                    smoke_records=first)
    save_json(out / "complete.json", complete)
    return complete


def prepare(args):
    manifest_hash = data.digest(args.manifest)
    rows = manifest_rows(args.manifest, manifest_hash)
    src = Path(__file__).resolve().parent
    repo, archive = args.reference_repo.resolve(strict=True), args.archive.resolve(strict=True)
    files = [src / name for name in ("direct8_prepare.py", "mimic_concepts.py", "continuous_data.py")]
    files.extend([repo / "scripts/a0prime/datasets_io.py", repo / "a0prime_tokenizer.py"])
    stat = archive.stat()
    identity = dict(manifest_sha256=manifest_hash, chunksize=args.chunksize, smoke_records=args.smoke_records,
                    cache=str(args.cache.resolve(strict=True)), archive=str(archive), archive_bytes=stat.st_size,
                    archive_mtime_ns=stat.st_mtime_ns, code_sha256={p.name: data.digest(p) for p in files})
    # The reference reader explicitly reopens just the archive FD after fork.
    # Build the large MIMIC zip directory once and keep workers across all chunks.
    with ExitStack() as lifetime:
        pool = None

        def map_rows(batch):
            nonlocal pool
            if pool is None:
                data.IO = data.upstream(repo)
                data.ARCHIVE, data.CACHE, data.ARRAYS, data.REPLICATES = archive, args.cache, {}, False
                data.IO._zip(archive)
                pool = lifetime.enter_context(mp.get_context("fork").Pool(args.workers))
            return pool.imap(compact_record, batch, chunksize=min(8, max(1, len(batch) // args.workers)))

        return build_streams(args.out, rows, identity, map_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "cache", "reference-repo", "archive", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunksize", type=int, default=512)
    parser.add_argument("--smoke-records", type=int, default=16)
    args = parser.parse_args()
    if min(args.workers, args.chunksize, args.smoke_records) < 1:
        parser.error("workers, chunksize and smoke-records must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(prepare(args), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
