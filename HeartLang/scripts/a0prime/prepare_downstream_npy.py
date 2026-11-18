"""Build upstream fine-tuning inputs (not QRS caches) from complete source releases."""
import argparse
import ast
import importlib.util
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from a0prime_tokenizer import rail_fractions
from scripts.a0prime.datasets_io import (
    SPLITS, _bandpass, _downsample, _fold_mask, _merl_records, _wfdb, read_paths,
)

STAGES = ("train", "val", "test")
PTB_TASKS = ("all", "superdiagnostic", "subdiagnostic", "form", "rhythm", "diagnostic")


def _quality(data):
    return (~np.isfinite(data)).mean(axis=1), rail_fractions(data)


def _merl_waveform(record):
    if record.dataset == "CPSC2018":
        samples = loadmat(record.path)["ECG"][0][0][2][:, :2500]
        invalid, saturation = _quality(samples)
        samples = np.pad(samples, ((0, 0), (0, 2500)))
    else:
        samples = loadmat(record.path)["val"].astype(np.float32)
        invalid, saturation = _quality(samples)
    lower, upper = np.min(samples), np.max(samples)
    signal = _downsample(6 * (samples - lower) / (upper - lower) - 3)
    if record.dataset == "CSN":
        signal = _bandpass(signal)
    return signal, invalid, saturation


def _ptb_waveform(path):
    raw = _wfdb(path, 100)
    if raw.shape != (1000, 12):
        raise ValueError(f"malformed PTB record {path}")
    return raw, *_quality(raw.T)


def _array(path, shape):
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float64, shape=shape)


def _stream_inputs(directory, name, specs, waveform_shape, reader, pool):
    specs = list(specs)
    shape = (len(specs), *waveform_shape)
    data = _array(directory / f"{name}_data.npy", shape)
    invalid = _array(directory / f"{name}_invalid_fractions.npy", (len(specs), 12))
    saturation = _array(directory / f"{name}_saturation_fractions.npy", (len(specs), 12))
    # Keep the original index order even with several workers. An unreadable
    # source prevents publishing partial arrays as a complete training split.
    for i, (record, nan, rail) in enumerate(pool.imap(reader, specs, chunksize=8)):
        data[i], invalid[i], saturation[i] = record, nan, rail
    data.flush()
    invalid.flush()
    saturation.flush()
    return data, invalid, saturation


def prepare_merl(options, stage, dataset, pool):
    directory = stage / "data"
    directory.mkdir()
    recs = list(_merl_records(dataset, options["root"]))
    prefix, offset = ("icbeb", 7) if dataset == "CPSC2018" else ("chapman", 3)
    result = {}
    for split in STAGES:
        rows = [r for r in recs if r.split == split]
        frame = pd.read_csv(SPLITS / dataset / f"{prefix}_{split}.csv")
        _stream_inputs(directory, split, rows, (12, 1000), _merl_waveform, pool)
        np.save(directory / f"{split}_record_ids.npy", [r.record_id for r in rows])
        # iterrows()[label_start:] in the upstream script gives object-typed values.
        np.save(directory / f"{split}_labels.npy", frame.iloc[:, offset:].to_numpy(dtype=object))
        result[split] = len(rows)
        print(dataset, split, len(rows), flush=True)
    return {"data": result}


def ptb_selection(raw_root, task, output):
    """Use the vendored benchmark's actual selection, row order and class encoding."""
    source = SPLITS / "PTBXL/ecg_ptbxl_benchmarking/code/utils/utils.py"
    spec = importlib.util.spec_from_file_location("heartlang_ptb_benchmark", source)
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    frame = pd.read_csv(raw_root / "ptbxl_database.csv", index_col="ecg_id")
    frame.scp_codes = frame.scp_codes.map(ast.literal_eval)
    aggregated = benchmark.compute_label_aggregations(frame, str(raw_root) + "/", task)
    index, selected, labels, _ = benchmark.select_data(
        np.arange(len(frame)), aggregated, task, 0, str(output) + "/")
    return index, selected, labels


def prepare_ptb(options, stage, pool):
    root = options["root"]
    records = pd.read_csv(root / "ptbxl_database.csv", usecols=["filename_lr"])
    result = {}
    with TemporaryDirectory(dir=stage, prefix=".wfdb-") as scratch:
        raw, invalid, saturation = _stream_inputs(Path(scratch), "raw", (
            root / name for name in records.filename_lr
        ), (1000, 12), _ptb_waveform, pool)
        for task in PTB_TASKS:
            dest = stage / task
            dest.mkdir()
            indices, frame, labels = ptb_selection(root, task, dest)
            train = indices[_fold_mask(frame.strat_fold, "train")]
            # Match upstream sklearn's one-shot float64 mean/variance reduction.
            # Sample-major records, time, then channel order are all significant.
            scaler = StandardScaler().fit(raw[train].reshape(-1, 1))
            with (dest / "standard_scaler.pkl").open("wb") as f:
                pickle.dump(scaler, f)
            counts = {}
            for split in STAGES:
                keep = _fold_mask(frame.strat_fold, split)
                pos = indices[keep]
                data = _array(dest / f"{split}_data.npy", (len(pos), 1000, 12))
                for i in range(0, len(pos), 128):
                    block = raw[pos[i:i+128]]
                    data[i:i+len(block)] = scaler.transform(block.reshape(-1, 1)).reshape(block.shape)
                data.flush()
                del data
                np.save(dest / f"{split}_invalid_fractions.npy", invalid[pos])
                np.save(dest / f"{split}_saturation_fractions.npy", saturation[pos])
                np.save(dest / f"{split}_record_ids.npy", frame.index[keep].to_numpy(dtype=np.int64))
                np.save(dest / f"{split}_labels.npy", labels[keep])
                counts[split] = len(pos)
            result[task] = dict(**counts, scaler_mean=float(scaler.mean_[0]), scaler_scale=float(scaler.scale_[0]))
            print("PTB-XL", task, result[task], flush=True)
        del raw, invalid, saturation
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=Path, default=ROOT / "configs/paths.yaml")
    p.add_argument("--datasets", choices=["CPSC2018", "CSN", "PTB-XL"], nargs="+",
                   default=["CPSC2018", "CSN", "PTB-XL"])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    paths = read_paths(args.paths)
    for dataset in args.datasets:
        start = time.monotonic()
        options = paths[dataset]
        dest = options["prepared"]
        if dest.exists():
            raise FileExistsError(f"Use an empty destination: {dest} already exists")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent, prefix=f".{dest.name}-") as scratch:
            stage = Path(scratch) / dest.name
            stage.mkdir()
            with Pool(args.workers) as pool:
                result = prepare_ptb(options, stage, pool) if dataset == "PTB-XL" else prepare_merl(options, stage, dataset, pool)
            manifest = {"dataset": dataset, "source": str(options["root"]), "categories": result,
                        "elapsed_seconds": round(time.monotonic() - start, 1)}
            (stage / "prepared.json").write_text(json.dumps(manifest, indent=2) + "\n")
            os.rename(stage, dest)
        print(f"{dataset} published in {dest} ({manifest['elapsed_seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
