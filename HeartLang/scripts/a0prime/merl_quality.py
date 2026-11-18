"""Raw lead quality for the two MERL splits used by HeartLang."""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from scipy.io import loadmat

from a0prime_tokenizer import rail_fractions
from scripts.a0prime.datasets_io import SPLITS, iter_records, read_paths


def lead_quality(raw):
    return (~np.isfinite(raw)).mean(axis=1), rail_fractions(raw)


def preparation_paths(dataset):
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", type=Path, default=SPLITS.parents[1] / "configs/paths.yaml")
    parser.add_argument("--quality-only", action="store_true",
                        help="Add raw quality sidecars to existing complete upstream MERL splits")
    parser.add_argument("--workers", type=int, default=4, help="Workers for --quality-only")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    config = args.paths.resolve()
    with config.open() as stream:
        output = yaml.safe_load(stream).get("prepared_root") or "../datasets/ecg_datasets"
    dest = (config.parent / Path(output).expanduser()).resolve() / dataset / "data"
    records = list(iter_records(dataset, read_paths(config)))
    if args.quality_only:
        add_to_prepared(dataset, dest, records, args.workers)
        return None
    dest.mkdir(parents=True, exist_ok=True)
    return dest, {r.record_id: r.path for r in records}


def _read_quality(record):
    try:
        raw = loadmat(record.path)
        if record.dataset == "CPSC2018":
            samples = raw["ECG"][0][0][2][:, :2500]
        else:
            samples = raw["val"].astype(np.float32)
        if samples.ndim != 2 or samples.shape[0] != 12:
            raise ValueError("expected twelve channels")
        return lead_quality(samples), None
    except Exception as exc:
        # Preserve the existing row position. The cache writer skips nonfinite
        # quality metadata and logs that input index; it never assigns this row
        # somebody else's lead quality.
        return (np.full(12, np.nan), np.full(12, np.nan)), f"{type(exc).__name__}: {exc}"


def save_quality(dest, split, quality):
    invalid, saturation = (np.asarray(part, dtype=np.float64) for part in zip(*quality))
    if invalid.shape != saturation.shape or invalid.ndim != 2 or invalid.shape[1] != 12:
        raise ValueError(f"invalid {split} quality dimensions")
    for name, values in (("invalid", invalid), ("saturation", saturation)):
        np.save(dest / f"{split}_{name}_fractions.npy", values)


def add_to_prepared(dataset, dest, records, workers):
    # Only full original MERL splits have a known mapping from row to raw record.
    import pandas as pd
    prefix, offset = ("icbeb", 7) if dataset == "CPSC2018" else ("chapman", 3)
    with TemporaryDirectory(dir=dest, prefix=".lead-quality-") as staging, Pool(workers) as pool:
        for split in ("train", "val", "test"):
            selected = [r for r in records if r.split == split]
            prepared = np.load(dest / f"{split}_data.npy", mmap_mode="r")
            if prepared.shape[:2] != (len(selected), 12):
                raise ValueError(f"{split}: prepared rows do not match the original MERL split")
            expected = pd.read_csv(SPLITS / dataset / f"{prefix}_{split}.csv").iloc[:, offset:]
            # Upstream saves object labels; only read the user's own trusted prepared arrays.
            labels = np.load(dest / f"{split}_labels.npy", allow_pickle=True)
            if not np.array_equal(labels, expected.to_numpy()):
                raise ValueError(f"{split}: prepared label order differs from the MERL CSV")
            quality = []
            with (Path(staging) / f"{split}_quality_failures.jsonl").open("w") as errors:
                for i, (pair, error) in enumerate(pool.imap(_read_quality, selected, chunksize=8)):
                    if error:
                        errors.write(json.dumps({"input_index": i, "error": error}) + "\n")
                    quality.append(pair)
            save_quality(Path(staging), split, quality)
        for path in Path(staging).iterdir():
            os.replace(path, dest / path.name)
