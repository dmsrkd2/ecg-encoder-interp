"""Prepare native PTB-XL waveforms and unmodified paired tokenizer caches."""
import argparse
import importlib.util
import json
import os
from multiprocessing import Pool
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import yaml

from weights import HEARTLANG, identity, sha256, write_json

sys.path.insert(0, str(HEARTLANG))


def available_space(path, required):
    if shutil.disk_usage(path).free - required < 15 * 1024**3:
        raise RuntimeError("Requested artifact would leave less than 15 GiB free")


def read_waveform(path):
    from scripts.a0prime.prepare_downstream_npy import _ptb_waveform
    source = Path(path)
    inventory = [{"path": str(source.with_suffix(extension)),
                  "sha256": sha256(source.with_suffix(extension))} for extension in (".hea", ".dat")]
    return (*_ptb_waveform(source), inventory)


def prepare_raw(root, prereg, workers):
    folder = root / "prepared" / "raw"
    complete = folder / "complete.json"
    if complete.exists():
        return folder
    if folder.exists():
        raise FileExistsError(f"Preserving incomplete preparation: {folder}")
    folder.mkdir(parents=True)
    raw_root = Path(prereg["raw_root"])
    metadata = pd.read_csv(raw_root / "ptbxl_database.csv", index_col="ecg_id")
    count = len(metadata)
    available_space(root, count * 1000 * 12 * 8)
    data = np.lib.format.open_memmap(folder / "data.npy", "w+", dtype=np.float64, shape=(count, 1000, 12))
    quality = {name: np.lib.format.open_memmap(folder / f"{name}.npy", "w+", dtype=np.float64,
                                              shape=(count, 12)) for name in ("invalid", "saturation")}
    paths = [str(raw_root / name) for name in metadata.filename_lr]
    digest = __import__("hashlib").sha256()
    started = time.monotonic()
    with (folder / "source_inventory.csv").open("w", newline="") as inventory_file, Pool(workers) as pool:
        import csv
        inventory_writer = csv.DictWriter(inventory_file, fieldnames=("path", "sha256"))
        inventory_writer.writeheader()
        for i, (wave, invalid, saturation, sources) in enumerate(pool.imap(read_waveform, paths, chunksize=16)):
            if wave.shape != (1000, 12) or not np.isfinite(wave).all():
                raise ValueError(f"Invalid waveform shape or values at row {i}")
            data[i] = wave
            quality["invalid"][i], quality["saturation"][i] = invalid, saturation
            digest.update(np.ascontiguousarray(wave).tobytes())
            inventory_writer.writerows(sources)
            if (i + 1) % 2000 == 0:
                print(f"100 Hz 원 파형 준비: {i + 1}/{count}건", flush=True)
    data.flush()
    for array in quality.values():
        array.flush()
    np.save(folder / "record_ids.npy", metadata.index.to_numpy(dtype=np.int64))
    write_json(folder / "config.json", {**identity(), "inputs": prereg["inputs"], "workers": workers,
                                        "recipe": "unmodified prepare_downstream_npy._ptb_waveform",
                                        "records": count, "waveform_content_sha256": digest.hexdigest()})
    write_json(complete, {"seconds": time.monotonic() - started, "records": count,
                          "data_sha256": sha256(folder / "data.npy")})
    return folder


def selection(prereg, task):
    raw_root = Path(prereg["raw_root"])
    metadata = pd.read_csv(raw_root / "ptbxl_database.csv", index_col="ecg_id")
    if task == "all":
        return metadata, np.arange(len(metadata)), None
    from tempfile import TemporaryDirectory
    from scripts.a0prime.prepare_downstream_npy import ptb_selection
    with TemporaryDirectory() as temporary:
        indices, chosen, labels = ptb_selection(raw_root, task, Path(temporary))
    return chosen, np.asarray(indices), labels


def fit_scaler(root, data, train_rows, folder):
    path = folder / "scaler_train_temporary.npy"
    flat = np.lib.format.open_memmap(path, "w+", dtype=np.float64, shape=(len(train_rows), 1000, 12))
    for start in range(0, len(train_rows), 128):
        flat[start:start + 128] = data[train_rows[start:start + 128]]
    flat.flush()
    scaler = StandardScaler().fit(flat.reshape(-1, 1))
    del flat
    path.unlink()
    return scaler


def tokenize_row(item):
    row, raw_folder, mean, scale, settings = item
    from QRSTokenizer import QRSTokenizer
    raw_folder = Path(raw_folder)
    wave = np.load(raw_folder / "data.npy", mmap_mode="r")[row]
    wave = ((wave - mean) / scale).T
    quality = {name: np.load(raw_folder / f"{name}.npy", mmap_mode="r")[row]
               for name in ("invalid", "saturation")}
    output = []
    for variant in ("A0", "A0prime_v2"):
        tokenizer = QRSTokenizer(100, 256, 96, None, "train", list(range(12)),
                                 variant=variant, config=settings)
        result = tokenizer.tokenize_record(wave, quality["invalid"], quality["saturation"])
        output.append((result["data"], result["in_chans"], result["in_times"],
                       result.get("own_mask", np.zeros((256, 96), dtype=bool))))
    return output


def prepare_task(root, prereg, task, workers):
    folder = root / "prepared" / task
    if (folder / "complete.json").exists():
        return folder
    if folder.exists():
        raise FileExistsError(f"Preserving incomplete task cache: {folder}")
    raw_folder = prepare_raw(root, prereg, workers)
    folder.mkdir(parents=True)
    frame, rows, labels = selection(prereg, task)
    split = np.where(frame.strat_fold <= 8, "train", np.where(frame.strat_fold == 9, "val", "test"))
    available_space(root, len(frame) * 256 * 96 * 9 + int(sum(split == "train")) * 1000 * 12 * 8)
    raw = np.load(raw_folder / "data.npy", mmap_mode="r")
    scaler = fit_scaler(root, raw, rows[split == "train"], folder)
    count = len(frame)
    arrays = {}
    for arm in ("A0", "v2_own"):
        arm_folder = folder / arm
        arm_folder.mkdir()
        arrays[arm] = {
            "data": np.lib.format.open_memmap(arm_folder / "data.npy", "w+", dtype=np.float32, shape=(count, 256, 96)),
            "chans": np.lib.format.open_memmap(arm_folder / "chans.npy", "w+", dtype=np.int32, shape=(count, 256)),
            "times": np.lib.format.open_memmap(arm_folder / "times.npy", "w+", dtype=np.int32, shape=(count, 256)),
        }
    arrays["v2_own"]["own"] = np.lib.format.open_memmap(folder / "v2_own/own.npy", "w+", dtype=np.uint8,
                                                      shape=(count, 256, 96))
    settings_path = HEARTLANG / "configs/a0prime.yaml"
    settings = yaml.safe_load(settings_path.read_text())
    started = time.monotonic()
    tasks = ((int(row), str(raw_folder), float(scaler.mean_[0]), float(scaler.scale_[0]), settings) for row in rows)
    with Pool(workers) as pool:
        for i, results in enumerate(pool.imap(tokenize_row, tasks, chunksize=16)):
            for arm, result in zip(("A0", "v2_own"), results):
                arrays[arm]["data"][i], arrays[arm]["chans"][i], arrays[arm]["times"][i] = result[:3]
                if arm == "v2_own":
                    arrays[arm]["own"][i] = result[3]
            if (i + 1) % 2000 == 0:
                print(f"{task} 두 전처리 캐시: {i + 1}/{count}건", flush=True)
    for arm_arrays in arrays.values():
        for array in arm_arrays.values():
            array.flush()
    np.save(folder / "record_ids.npy", frame.index.to_numpy(dtype=np.int64))
    np.save(folder / "patient_ids.npy", frame.patient_id.to_numpy())
    np.save(folder / "splits.npy", split)
    np.save(folder / "source_rows.npy", rows)
    if labels is not None:
        np.save(folder / "labels.npy", labels)
    counts = {arm: {stage: {"records": int(sum(split == stage)),
                            "nonpadding_tokens": int((values["chans"][split == stage] > 0).sum()),
                            "empty_records": int(np.all(values["chans"][split == stage] == 0, axis=1).sum())}
                   for stage in ("train", "val", "test")} for arm, values in arrays.items()}
    write_json(folder / "config.json", {**identity(), "task": task, "inputs": prereg["inputs"],
                                        "preregistration_sha256": sha256(root / "preregistration.json"),
                                        "tokenizer_settings_sha256": sha256(settings_path),
                                        "raw_content_sha256": json.loads((raw_folder / "config.json").read_text())["waveform_content_sha256"],
                                        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
                                        "counts": counts, "workers": workers})
    write_json(folder / "complete.json", {"seconds": time.monotonic() - started,
                                          "files": {str(path.relative_to(folder)): sha256(path)
                                                    for path in folder.rglob("*.npy")}})
    print(f"{task} 캐시 완료: {count}건, {time.monotonic() - started:.1f}초", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=("superdiagnostic", "all"), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    config = json.loads((root / "preregistration.json").read_text())
    os.chdir(root)
    prepare_task(root, config, args.task, args.workers)
