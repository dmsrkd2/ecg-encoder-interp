"""Phase 2 cache selection, owned-sample losses, and physical overlap diagnostics."""
import bisect
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

VARIANTS = ("A0", "A0prime_v2")
HR_BINS = ("<60", "60–80", "80–100", "100–120", "≥120", "unknown")


def check_arm(variant, mask):
    if variant not in VARIANTS or mask not in ("none", "own") or (variant == "A0" and mask != "none"):
        raise ValueError(f"Unsupported tokenizer/mask combination: {variant}/{mask}")


def variant_cache_path(path, variant):
    """Resolve an unsuffixed upstream cache path to the selected variant's sibling."""
    parts = list(Path(path).expanduser().parts)
    for index, part in enumerate(parts):
        if part.endswith("_QRS") and variant != "A0":
            parts[index] = f"{part}_{variant}"
        elif part.endswith(("_QRS_A0prime", "_QRS_A0prime_v2")):
            actual = part.split("_QRS_", 1)[1]
            if actual != variant:
                raise ValueError(f"Cache {part} uses {actual}, requested {variant}")
    return Path(*parts)


def verify_cache_variant(folder, variant):
    marker = Path(folder) / "cache_summary.json"
    if marker.is_file():
        actual = json.loads(marker.read_text()).get("variant")
        if actual != variant:
            raise ValueError(f"Cache {folder} uses {actual}, requested {variant}")
    elif variant != "A0" and not any(part.endswith(f"_QRS_{variant}") for part in Path(folder).parts):
        raise ValueError(f"Missing variant identity for {folder}: expected {marker.name}")


def mimic_cache_folders(root, shards, variant, manifest):
    from utils.QRSDataset import pretraining_folders

    if root is None:
        root = "datasets/ecg_datasets/MIMIC-IV_QRS"
        if variant == "A0" and manifest is None and shards is None:
            shards = (0, 2, 3, 4, 5, 6, 7)
    root = variant_cache_path(root, variant)
    groups = pretraining_folders(root, shards)
    for folders in groups:
        for folder in folders:
            verify_cache_variant(folder, variant)
    return groups


def check_checkpoint_arm(checkpoint, variant, input_mask=None):
    settings = checkpoint.get("args")
    previous = getattr(settings, "tokenizer_variant", "A0")
    if previous != variant or (input_mask is not None and getattr(settings, "input_mask", "none") != input_mask):
        raise ValueError(f"Checkpoint tokenizer or backbone input mask does not match this run: {previous} versus {variant}")


def owned_reconstruction(rec, target, own):
    """Mean across words; original full-word zero-target objective for empty words."""
    squared = (rec.float() - target.float()).square()
    weights = own.to(squared.dtype)
    count = weights.sum(-1)
    per_word = (squared * weights).sum(-1) / count.clamp_min(1)
    return torch.where(count > 0, per_word, squared.mean(-1)).mean()


def load_array(folder, stage, suffix):
    return np.load(Path(folder) / f"{stage}_{suffix}.npy", mmap_mode="r", allow_pickle=False)


class Phase2Corpus(Dataset):
    """Map split manifests to physical shard rows, loading waveform pages on demand."""
    def __init__(self, folders, stage, *, mask=False, diagnostics=False, manifest=None, manifest_row="source_row"):
        self.blocks = []
        self.ends = []
        self.diagnostics = diagnostics
        self.mask = mask
        by_shard = {}
        if manifest:
            with open(manifest, newline="") as stream:
                for row in csv.DictReader(stream):
                    key = int(row["batch"])
                    by_shard.setdefault(key, []).append((int(row[manifest_row]),str(row["record_id"])))
        for folder in folders:
            folder = Path(folder)
            key = int(folder.name[6:]) if folder.name.startswith("batch_") else 0
            if manifest and key not in by_shard:
                continue
            data = load_array(folder, stage, "data")
            rows = None
            if manifest:
                chosen = by_shard.pop(key)
                rows = np.array([index for index, _ in chosen],dtype=np.int64)
                if np.any(rows < 0) or np.any(rows >= len(data)) or np.unique(rows).size != rows.size:
                    raise ValueError(f"Invalid/repeated {manifest_row} in {manifest}, shard {key}")
                id_file = folder / f"{stage}_record_ids.npy"
                if not id_file.is_file():
                    raise FileNotFoundError(f"Cannot verify manifest IDs without {id_file}")
                ids = np.load(id_file, mmap_mode="r", allow_pickle=False)[rows].astype(str)
                if not np.array_equal(ids, [record_id for _, record_id in chosen]):
                    raise ValueError(f"Manifest IDs differ from cache rows at {folder}")
            fields = {"data":data, "ch":load_array(folder,stage,"data_in_chans"),
                      "time":load_array(folder,stage,"data_in_times")}
            if mask or diagnostics:
                fields["own"] = load_array(folder,stage,"own_mask")
            if diagnostics:
                fields["start"] = load_array(folder,stage,"word_starts")
                fields["hr"] = load_array(folder,stage,"heart_rate")
            if any(len(arr) != len(data) for arr in fields.values()):
                raise ValueError(f"Unaligned cache sidecars at {folder}")
            self.blocks.append((fields,rows))
            self.ends.append((self.ends[-1] if self.ends else 0) + (len(data) if rows is None else len(rows)))
        if by_shard:
            raise ValueError(f"Manifest mentions unavailable shards: {list(by_shard)}")
        if not self.ends or not self.ends[-1]:
            raise ValueError("Empty training split")

    def __len__(self):
        return self.ends[-1]

    def _locate(self, idx):
        shard = bisect.bisect_right(self.ends,idx)
        fields, rows = self.blocks[shard]
        offset = idx - (self.ends[shard-1] if shard else 0)
        return fields, (offset if rows is None else rows[offset])

    def __getitem__(self, idx):
        fields, row = self._locate(idx)
        sample = (fields["data"][row], fields["ch"][row], fields["time"][row])
        if self.mask:
            sample += (fields["own"][row],)
        if self.diagnostics:
            sample += (idx,)
        return sample

    def physical_support(self, idx):
        f,i = self._locate(idx)
        return f["start"][i],f["own"][i],f["ch"][i],float(f["hr"][i])


def add_leakage(counts, support, masked, variant, input_mask, n_samples=1000):
    """Count masked owned samples present in any unmasked word with the same lead."""
    start,own,chan,hr = support
    own = np.asarray(own,dtype=bool)
    masked = np.asarray(masked,dtype=bool)
    pos = np.clip(start[:,None] + np.arange(own.shape[-1]), 0, n_samples-1)
    key = np.asarray(chan)[:,None] * n_samples + pos
    targets = key[own & masked[:,None] & (chan[:,None] > 0)]
    visible = (~masked & (chan > 0))[:,None]
    raw = visible & (own if variant == "A0" else np.ones_like(own))
    effective = raw & own if input_mask == "own" else raw
    group = int(np.searchsorted([60,80,100,120],hr,side="right")) if np.isfinite(hr) and hr>0 else 5
    counts[group] += (len(targets), np.isin(targets,key[raw]).sum(), np.isin(targets,key[effective]).sum())


def publish_leakage(counts, device, path, batches):
    import torch.distributed as dist
    packed = torch.as_tensor(counts,dtype=torch.int64,device=device)
    if dist.is_initialized():
        dist.all_reduce(packed)
        if dist.get_rank() != 0:
            return
    rows = []
    for name,(den,raw,effective) in zip(HR_BINS,packed.tolist()):
        rows.append(dict(hr_bin=name,masked_own_samples=den,raw_overlap_samples=raw,
                         effective_overlap_samples=effective,raw_rate=raw/den if den else None,
                         effective_rate=effective/den if den else None))
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"batches_per_rank":batches,"bins":rows},indent=2) + "\n")
    os.replace(tmp,path)


def file_digest(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
