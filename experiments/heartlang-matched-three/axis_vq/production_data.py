"""Record-aligned reads from the original A0 training caches, without copying a shard."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class A0ManifestDataset(Dataset):
    """Select source rows in the exact CSV order; validate against original global indices."""

    array_names = ("data", "data_in_chans", "data_in_times")

    def __init__(self, cache_root, manifest, limit=None):
        self.root = Path(cache_root)
        self.manifest = Path(manifest)
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive")
        self.manifest_sha256 = file_sha256(self.manifest)
        table = pd.read_csv(self.manifest, nrows=limit, usecols=["record_id", "manifest_index", "batch", "source_row"],
                            dtype={"record_id": str, "manifest_index": "int64", "batch": "int64", "source_row": "int64"})
        if (table.empty or table.record_id.isna().any() or table.record_id.duplicated().any()
                or table.manifest_index.duplicated().any() or table[["batch", "source_row"]].duplicated().any()):
            raise ValueError("Manifest must contain unique nonmissing records and cache locations")
        self.record_ids_sha256 = hashlib.sha256(("\n".join(table.record_id) + "\n").encode()).hexdigest()
        self.batches = table.batch.to_numpy(copy=True)
        self.rows = table.source_row.to_numpy(copy=True)
        for batch_no, group in table.groupby("batch", sort=False):
            folder = self.root / f"batch_{batch_no}"
            ids = np.load(folder / "train_record_indices.npy", mmap_mode="r", allow_pickle=False)
            rows = group.source_row.to_numpy()
            if (ids.ndim != 1 or rows.min() < 0 or rows.max() >= len(ids)
                    or not np.array_equal(ids[rows], group.manifest_index.to_numpy())):
                raise ValueError(f"Manifest disagrees with original training records in {folder}")
            for name, tail in zip(self.array_names, [(256, 96), (256,), (256,)]):
                arr = np.load(folder / f"train_{name}.npy", mmap_mode="r", allow_pickle=False)
                if arr.shape != (len(ids), *tail):
                    raise ValueError(f"Unexpected original A0 {name} shape {arr.shape} in {folder}")
        self._shards = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        batch = int(self.batches[i])
        if batch not in self._shards:
            directory = self.root / f"batch_{batch}"
            # Private copy-on-write mapping permits torch views without allowing writes to source data.
            self._shards[batch] = [np.load(directory / f"train_{key}.npy", mmap_mode="c", allow_pickle=False)
                                   for key in self.array_names]
        row = int(self.rows[i])
        x, ch, tm = (torch.from_numpy(array[row]) for array in self._shards[batch])
        return x.float(), ch.long(), tm.long()
