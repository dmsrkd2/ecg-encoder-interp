"""Freeze study IDs and original split rows once; never resample in a training run."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a0prime.datasets_io import _mimic_manifest, read_paths

TASKS = {
    "superdiagnostic": ("PTB-XL", "superdiagnostic"), "subdiagnostic": ("PTB-XL", "subdiagnostic"),
    "form": ("PTB-XL", "form"), "rhythm": ("PTB-XL", "rhythm"),
    "CPSC2018": ("CPSC2018", "data"), "CSN": ("CSN", "data"),
}


def settings(file):
    file = Path(file).resolve()
    config = yaml.safe_load(file.read_text())
    return read_paths(file), (file.parent / config["phase2_root"]).resolve(), (file.parent / config["mimic_a0_cache"]).resolve()


def sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lp_indices(size, percent):
    if percent == 100:
        return np.arange(size, dtype=np.int64)
    # Reproduction control/downstream.py --seed 0 --sampling_method random.
    # set_seed(0) runs before ECGDatasetFinetune.random_sampling.
    return np.asarray(random.Random(0).sample(range(size), int(size * (percent / 100))), dtype=np.int64)


def _mimic_ids(root, legacy, dest):
    dest.mkdir()
    _, records = _mimic_manifest(root)
    ids = records["study_id"].to_numpy(dtype=str)
    if len(set(ids)) != len(ids):
        raise ValueError("MIMIC study IDs are not unique")
    result = {}
    for split in ("train", "val"):
        tables = []
        for batch, first in enumerate(range(0, len(ids), 100100)):
            ix = np.arange(first, min(first + 100100, len(ids)), dtype=np.int64)
            train, val = train_test_split(ix, test_size=0.1, random_state=0)
            official = train if split == "train" else val
            path = legacy / f"batch_{batch}/{split}_record_indices.npy"
            source_rows = np.load(path, mmap_mode="r")
            if not np.array_equal(source_rows, official):
                raise ValueError(f"original A0 split and source release differ: {path}")
            tables.append(pd.DataFrame(dict(record_id=ids[official], manifest_index=official,
                                            batch=batch, source_row=np.arange(len(official)))))
        frame = pd.concat(tables, ignore_index=True)
        permutation = np.random.RandomState(0).permutation(len(frame))
        sizes = {"smoke": 450 if split == "train" else 50, "full": len(frame),
                 "screening": 100000 if split == "train" else len(frame)}
        if split == "train":
            sizes["intrinsic"] = 10000
        for scope, size in sizes.items():
            selected = frame if size == len(frame) else frame.iloc[np.sort(permutation[:size])]
            cache_row = selected.groupby("batch", sort=False).cumcount() if scope == "smoke" else selected.source_row
            selected = selected.assign(cache_row=cache_row)
            name = f"{scope}_{split}.csv"
            selected.to_csv(dest / name, index=False)
            result[name] = {"rows": len(selected), "sha256": sha256(dest / name)}
    return result


def build(config):
    paths, root, legacy = settings(config)
    output = root / "manifests"
    root.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"preserving existing manifests in {output}")
    with TemporaryDirectory(dir=root, prefix=".ids-") as scratch:
        stage = Path(scratch) / "manifests"
        stage.mkdir()
        lp = {}
        for task, (dataset, category) in TASKS.items():
            ids = np.load(paths[dataset]["prepared"] / category / "train_record_ids.npy").astype(str)
            if len(ids) != len(np.unique(ids)):
                raise ValueError(f"{task} train IDs not unique")
            folder = stage / "lp" / task
            folder.mkdir(parents=True)
            lp[task] = {}
            for pct in (1, 10, 100):
                selected = lp_indices(len(ids), pct)
                prefix = f"train_{pct}pct"
                indices_file = folder / (prefix + "_indices.npy")
                ids_file = folder / (prefix + "_ids.npy")
                np.save(indices_file, selected)
                np.save(ids_file, ids[selected])
                lp[task][str(pct)] = {"n": len(selected), "index_sha256": sha256(indices_file),
                                      "id_sha256": sha256(ids_file)}
        mimic = _mimic_ids(paths["MIMIC-IV-ECG"]["root"], legacy, stage / "mimic")
        provenance = {
            "seed": 0, "mimic": mimic, "lp": lp,
            "mimic_split": "manifest order, train_test_split(test_size=.1, random_state=0) per 100100; every row matches existing A0 batch_0..7",
            "mimic_selection": "RandomState(0) permutation of original concatenated split rows; fixed prefixes, then restored original order",
            "lp_selection": "Reconstructed from meta1 reproduction control/downstream.py --seed 0 --sampling_method random and upstream random.sample; no historical subset artifact in reproduction results. Each percentage starts at the same seed; 100% keeps original order.",
        }
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        os.rename(stage, output)
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths", type=Path, default=ROOT / "configs/paths.yaml")
    build(p.parse_args().paths)
