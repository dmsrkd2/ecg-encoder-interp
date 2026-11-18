"""Read original HeartLang tokenizer inputs and separate physical-unit signals."""
from __future__ import annotations

import ast
import csv
from functools import lru_cache
import os
import pickle
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import yaml
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, resample
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from a0prime_tokenizer import rail_fractions

DATASETS = ("CPSC2018", "CSN", "PTB-XL", "MIMIC-IV-ECG")
SPLITS = Path(__file__).resolve().parents[2] / "datasets/dataset_preprocess"
PREP_FILTER = butter(5, [0.67 / 50, 40 / 50], btype="band")
MIMIC_CHANNELS = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]
_ARCHIVES = {}


@dataclass(frozen=True)
class Record:
    dataset: str
    record_id: str
    split: str
    path: str
    reference_bpm: float | None = None
    archive: str | None = None
    scaler: tuple[float, float] | None = None
    prepared_index: int | None = None


@dataclass
class Signal:
    data: np.ndarray            # 12 x samples, in HeartLang input units
    nan_fraction: np.ndarray | None    # nonfinite fraction per input lead, before cleaning
    physical_mv: np.ndarray | None  # 12 x samples in mV, same time grid as data
    saturation_fraction: np.ndarray | None  # per lead before scaling, filtering or artificial padding


def read_paths(yaml_path):
    yaml_path = Path(yaml_path).resolve()
    with yaml_path.open() as stream:
        paths = yaml.safe_load(stream) or {}
    result = {
        dataset: {k: (yaml_path.parent / Path(v).expanduser()).resolve()
                  for k, v in (options or {}).items() if v}
        for dataset, options in paths.items() if dataset in DATASETS
    }
    prepared = (yaml_path.parent / Path(paths.get("prepared_root") or "../datasets/ecg_datasets").expanduser()).resolve()
    for dataset, folder in (("CPSC2018", "CPSC2018"), ("CSN", "CSN"), ("PTB-XL", "PTBXL")):
        result.setdefault(dataset, {}).setdefault("prepared", prepared / folder)
    return result


def _zip(path):
    # On Linux fork workers inherit the index of ~1.6M members. A fresh open
    # file description per process prevents interleaved seeks on the same fd.
    key = str(path)
    pid = os.getpid()
    if key not in _ARCHIVES:
        _ARCHIVES[key] = (pid, zipfile.ZipFile(key))
    owner, archive = _ARCHIVES[key]
    if owner != pid:
        archive.fp.close()
        archive.fp = open(key, "rb")
        _ARCHIVES[key] = (pid, archive)
    return archive


@contextmanager
def _mimic_file(root, name):
    if root.is_dir():
        with (root / name).open("rb") as stream:
            yield stream
    else:
        with _zip(root).open(name) as stream:
            yield stream


def _indices(size, limit, seed):
    if limit is None or limit >= size:
        return np.arange(size)
    return np.sort(np.random.RandomState(seed).permutation(size)[:limit])


def _mimic_manifest(root):
    prefix = ""
    archived = root.is_file()
    if archived:
        archive = _zip(root)
        manifest, = (n for n in archive.NameToInfo if n.rsplit("/", 1)[-1] == "record_list.csv")
        prefix = manifest[:-len("record_list.csv")]
    with _mimic_file(root, prefix + "record_list.csv") as stream:
        frame = pd.read_csv(stream, usecols=["study_id", "path"], dtype=str)
    return prefix, frame


def _mimic_spec(root, prefix, row, split, reference=None):
    rel = row.path.removeprefix("./")
    archived = root.is_file()
    return Record("MIMIC-IV-ECG", row.study_id, split, prefix + rel if archived else str(root / rel),
                  reference, str(root) if archived else None)


def mimic_split_records(root, batch, split, limit=None):
    """Manifest indices and lightweight record specs in upstream split order."""
    if batch < 0 or split not in ("train", "val") or (limit is not None and limit < 1):
        raise ValueError("invalid MIMIC batch, split or limit")
    root = Path(root)
    prefix, frame = _mimic_manifest(root)
    first = batch * 100100
    if first >= len(frame):
        raise ValueError(f"batch_{batch} outside manifest of {len(frame)} records")
    batch_indices = np.arange(first, min(first + 100100, len(frame)))
    train, val = train_test_split(batch_indices, test_size=0.1, random_state=0)
    indices = (train if split == "train" else val)[:limit]
    specs = [_mimic_spec(root, prefix, row, split) for row in frame.iloc[indices].itertuples()]
    return indices, specs


def _mimic_records(root, options, limit, seed):
    prefix, frame = _mimic_manifest(root)
    take = _indices(len(frame), min(20000, limit) if limit is not None else 20000, seed)
    is_val = np.zeros(len(frame), dtype=bool)
    for first in range(0, len(frame), 100100):
        # Upstream splits each 100100-row batch independently with seed 0.
        _, val = train_test_split(np.arange(first, min(first + 100100, len(frame))),
                                  test_size=0.1, random_state=0)
        is_val[val] = True
    selected = frame.iloc[take]
    study_ids = set(selected.study_id)
    rr = {}
    override = options.get("measurements")
    if override:
        measurements = Path(override).open("rb")
    else:
        measurements = _mimic_file(root, prefix + "machine_measurements.csv")
    try:
        with measurements as stream:
            chunks = pd.read_csv(stream, usecols=["study_id", "rr_interval"],
                                 dtype={"study_id": str}, chunksize=50000)
            for chunk in chunks:
                matched = chunk[chunk.study_id.isin(study_ids)]
                for row in matched.itertuples(index=False):
                    interval = pd.to_numeric(row.rr_interval, errors="coerce")
                    if np.isfinite(interval) and 0 < interval < 29999:
                        rr[row.study_id] = 60000 / interval
    except (KeyError, FileNotFoundError):
        if override:
            raise
    for index, row in selected.iterrows():
        yield _mimic_spec(root, prefix, row, "val" if is_val[index] else "train", rr.get(row.study_id))


def _wfdb(path, fs):
    waveform, fields = wfdb.rdsamp(str(path))
    if fields["fs"] != fs or waveform.shape[1] != 12:
        raise ValueError(f"expected 12 leads at {fs} Hz")
    if any(unit.casefold() != "mv" for unit in fields["units"]):
        raise ValueError("WFDB physical units must be mV")
    return waveform


def _ptb_scaler(root, rows, saved, scratch=None):
    if saved and saved.is_file():
        # This is the user's own fitted upstream all-task scaler.
        with saved.open("rb") as stream:
            scaler = pickle.load(stream)
    else:
        # Match the upstream one-shot fit, including its floating-point reduction
        # order, without holding a Python list of all training ECGs in memory.
        train = rows.loc[rows.strat_fold <= 8, "filename_lr"]
        with tempfile.TemporaryFile(dir=scratch) as tmp:
            data = np.memmap(tmp, mode="w+", dtype="float64", shape=(len(train), 1000, 12))
            for i, name in enumerate(train):
                data[i] = _wfdb(root / name, 100)
            scaler = StandardScaler().fit(data.reshape(-1, 1))
            del data
    if len(scaler.scale_) != 1:
        raise ValueError("expected the one-feature PTBXL/all StandardScaler")
    return (float(scaler.mean_[0]), float(scaler.scale_[0]))


def _ptb_hr(options):
    hr = {}
    if options.get("features"):
        table = pd.read_csv(options["features"], usecols=["ecg_id", "HR_Ventr_Global"])
        values = pd.to_numeric(table["HR_Ventr_Global"], errors="coerce")
        valid = np.isfinite(values) & (values > 0) & (values < 29999)
        hr = dict(zip(table.ecg_id[valid], values[valid]))
    return hr


def _ptb_records(root, options):
    frame = pd.read_csv(root / "ptbxl_database.csv")
    # Count each ECG once in the upstream 'all' SCP task, with original folds.
    frame = frame[frame.scp_codes.map(lambda c: bool(ast.literal_eval(c)))]
    scale = _ptb_scaler(root, frame, options.get("scaler"), options.get("scaler_scratch"))
    hr = _ptb_hr(options)
    for row in frame.itertuples(index=False):
        split = {9: "val", 10: "test"}.get(row.strat_fold, "train")
        yield Record("PTB-XL", str(row.ecg_id), split, str(root / row.filename_lr),
                     hr.get(row.ecg_id), scaler=scale)


def _merl_records(dataset, root):
    prefix = "icbeb" if dataset == "CPSC2018" else "chapman"
    # Original CPSC is often distributed across TrainingSet1/2/3 subdirectories.
    files = {p.stem: p for p in root.rglob("A*.mat")} if dataset == "CPSC2018" else {}
    for split in ("train", "val", "test"):
        with (SPLITS / dataset / f"{prefix}_{split}.csv").open() as stream:
            for row in csv.DictReader(stream):
                if dataset == "CPSC2018":
                    name = row["filename"]
                    path = files.get(name, root / (name + ".mat"))
                else:
                    path = root / row["ecg_path"].removeprefix("/chapman/")
                    name = path.stem
                yield Record(dataset, name, split, str(path))


def iter_records(dataset, paths, limit=None, seed=0):
    """Enumerate once before forking workers. Missing configured roots raise FileNotFoundError."""
    options = paths.get(dataset, {})
    path = options.get("root")
    if not path or not Path(path).exists():
        raise FileNotFoundError(f"{dataset} waveform root is unavailable in paths config")
    if limit is not None and limit < 1:
        raise ValueError("record limit must be positive")
    root = Path(path)
    if dataset == "MIMIC-IV-ECG":
        yield from _mimic_records(root, options, limit, seed)
        return
    if dataset == "PTB-XL":
        records = list(_ptb_records(root, options))
    elif dataset in ("CPSC2018", "CSN"):
        records = list(_merl_records(dataset, root))
    else:
        raise ValueError(f"unknown dataset {dataset}")
    for i in _indices(len(records), limit, seed):
        yield records[i]


def _downsample(data):
    # The upstream per-lead assignment to a float64 array matters for CSN (float32).
    length = int(data.shape[1] * (100 / 500))
    return np.array([resample(lead, length) for lead in data], dtype=np.float64)


def _bandpass(data):
    return np.stack([filtfilt(*PREP_FILTER, lead) for lead in data])


def _mimic_signal(spec):
    if spec.archive:
        with tempfile.TemporaryDirectory(prefix="heartlang-ecg-") as scratch:
            base = Path(scratch) / Path(spec.path).name
            for ext in (".hea", ".dat"):
                base.with_suffix(ext).write_bytes(_zip(spec.archive).read(spec.path + ext))
            raw = _wfdb(base, 500).T
    else:
        raw = _wfdb(spec.path, 500).T
    fractions = (~np.isfinite(raw)).mean(axis=1)[MIMIC_CHANNELS]
    saturation = rail_fractions(raw)[MIMIC_CHANNELS]
    # The active upstream MIMIC function fills NaNs only, sequentially per lead.
    for lead in raw:
        if np.isnan(lead).all():
            lead.fill(0)
            continue
        for j in np.flatnonzero(np.isnan(lead)):
            window = lead[max(0, j - 6):j + 7]
            valid = window[~np.isnan(window)]
            lead[j] = valid.mean() if len(valid) else 0
    values = _bandpass(_downsample(raw)[MIMIC_CHANNELS])
    return Signal(values, fractions, values, saturation)


def load_record(spec):
    """Return HeartLang input, pre-imputation lead quality, and mV on the same time grid."""
    if spec.prepared_index is not None:
        return _prepared_signal(spec)
    if spec.dataset == "MIMIC-IV-ECG":
        return _mimic_signal(spec)
    if spec.dataset == "PTB-XL":
        raw = _wfdb(spec.path, 100).T
        mean, scale = spec.scaler
        return Signal((raw - mean) / scale, (~np.isfinite(raw)).mean(axis=1), raw, rail_fractions(raw))
    path = Path(spec.path)
    if spec.dataset == "CPSC2018":
        raw = loadmat(path)["ECG"][0][0][2][:, :2500]
        fractions = (~np.isfinite(raw)).mean(axis=1)
        saturation = rail_fractions(raw)
        raw = np.pad(raw, ((0, 0), (0, 2500)))
        physical = _downsample(raw)
    elif spec.dataset == "CSN":
        raw = loadmat(path)["val"].astype(np.float32)
        fractions = (~np.isfinite(raw)).mean(axis=1)
        saturation = rail_fractions(raw)
        physical = None
        if path.with_suffix(".hea").is_file():
            physical = _bandpass(_downsample(_wfdb(path.with_suffix(""), 500).T))
    else:
        raise ValueError(f"unknown dataset {spec.dataset}")
    lower, upper = raw.min(), raw.max()
    values = _downsample(6 * (raw - lower) / (upper - lower) - 3)
    if spec.dataset == "CSN":
        values = _bandpass(values)
    return Signal(values, fractions, physical, saturation)


@lru_cache(maxsize=96)
def _npy(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _prepared_signal(spec):
    path = Path(spec.path)
    row = spec.prepared_index
    data = _npy(path)[row]
    if spec.dataset == "PTB-XL":
        data = data.T
    def quality(kind):
        file = path.with_name(f"{spec.split}_{kind}_fractions.npy")
        return _npy(file)[row] if file.is_file() else None
    return Signal(data, quality("invalid"), None, quality("saturation"))


def iter_prepared_records(dataset, paths, limit=None, seed=0, category="all"):
    """Enumerate pre-tokenization NPY rows without reconstructing waveform units."""
    options = paths[dataset]
    if dataset not in ("PTB-XL", "CPSC2018", "CSN"):
        raise ValueError(f"unsupported prepared dataset {dataset}")
    directory = Path(options["prepared"]) / (category if dataset == "PTB-XL" else "data")
    hr = _ptb_hr(options) if dataset == "PTB-XL" else {}
    specs = []
    for split in ("train", "val", "test"):
        data = directory / f"{split}_data.npy"
        ids_file = directory / f"{split}_record_ids.npy"
        if ids_file.is_file():
            ids = _npy(ids_file)
        elif dataset in ("CSN", "CPSC2018"):
            prefix, field = ("chapman", "ecg_path") if dataset == "CSN" else ("icbeb", "filename")
            with (SPLITS / dataset / f"{prefix}_{split}.csv").open() as stream:
                ids = [Path(row[field]).stem for row in csv.DictReader(stream)]
        else:
            from scripts.a0prime.prepare_downstream_npy import ptb_selection
            with tempfile.TemporaryDirectory() as scratch:
                _, frame, _ = ptb_selection(options["root"], category, Path(scratch))
            ids = frame.loc[_fold_mask(frame.strat_fold, split)].index
        if len(_npy(data)) != len(ids):
            raise ValueError(f"ID alignment failed for {data}")
        specs.extend(Record(dataset, str(rid), split, str(data),
                            hr.get(int(rid)) if hr else None, prepared_index=i)
                     for i, rid in enumerate(ids))
    for i in _indices(len(specs), limit, seed):
        yield specs[i]


def _fold_mask(folds, split):
    return folds <= 8 if split == "train" else folds == (9 if split == "val" else 10)
