"""Prove that prepared comparison rows reproduce the original fine-tuning inputs."""
import importlib.util
import os
import pickle
from pathlib import Path

import numpy as np
import pytest
import wfdb
from scipy.io import loadmat

from scripts.a0prime.datasets_io import SPLITS, iter_prepared_records, load_record, read_paths

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset,category", [
    ("CPSC2018", "data"), ("CSN", "data"), ("PTB-XL", "all"), ("PTB-XL", "diagnostic"),
    ("PTB-XL", "superdiagnostic"), ("PTB-XL", "subdiagnostic"), ("PTB-XL", "form"), ("PTB-XL", "rhythm"),
])
def test_prepared_npy_matches_original_input(dataset, category):
    paths = read_paths(Path(os.environ.get("HEARTLANG_PATHS", ROOT / "configs/paths.yaml")))
    options = paths[dataset]
    source = options.get("root")
    directory = options["prepared"] / category
    if not source or not Path(source).is_dir() or not (directory / "train_data.npy").is_file():
        pytest.skip(f"{dataset}/{category}: raw or prepared waveform input unavailable")
    specs = list(iter_prepared_records(dataset, paths, limit=20, category=category))
    assert len(specs) == 20
    if dataset == "PTB-XL":
        import pandas as pd
        manifest = pd.read_csv(source / "ptbxl_database.csv", index_col="ecg_id")
        with (directory / "standard_scaler.pkl").open("rb") as handle:
            scaler = pickle.load(handle)
    else:
        fname = "CPSC2018/make_cpsc_dataset.py" if dataset == "CPSC2018" else "CSN/make_csn_datasets.py"
        spec = importlib.util.spec_from_file_location("upstream_prepare", SPLITS / fname)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        files = {p.stem: p for p in source.rglob("A*.mat" if dataset == "CPSC2018" else "JS*.mat")}
    for spec in specs:
        actual = load_record(spec)
        assert actual.physical_mv is None
        if dataset == "PTB-XL":
            row = manifest.loc[int(spec.record_id)]
            raw = wfdb.rdsamp(str(source / row.filename_lr))[0]
            expected = scaler.transform(raw.reshape(-1, 1)).reshape(raw.shape).T
        else:
            mat = loadmat(files[spec.record_id])
            if dataset == "CPSC2018":
                raw = np.pad(mat["ECG"][0][0][2][:, :2500], ((0, 0), (0, 2500)))
            else:
                raw = mat["val"].astype(np.float32)
            scaled = upstream.normalize_data(raw, -3, 3)
            reference = upstream.resample_signals(scaled[None], 500, 100)
            if dataset == "CSN":
                reference = upstream.bandpass_filter(reference, 0.67, 40, 100)
            expected = reference[0]
        assert actual.data.shape == expected.shape
        assert actual.data.dtype == expected.dtype
        assert actual.data.tobytes() == expected.tobytes()
