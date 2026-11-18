"""Write split-aligned tokenizer outputs without replacing an existing cache."""
import gzip
import json
import os
from shutil import disk_usage
from contextlib import ExitStack
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm


def cache_directory(path, variant):
    path = Path(path)
    if variant in ("A0prime", "A0prime_v2") and not any(
        part == variant or part.endswith("_QRS_" + variant) for part in path.parts
    ):
        return path / variant
    return path


def _encode(task):
    tokenizer, index, record, invalid, saturation = task
    try:
        result = tokenizer.tokenize_record(record, invalid_fractions=invalid, saturation_fractions=saturation)
        return index, result, None
    except Exception as exc:
        return index, None, f"{type(exc).__name__}: {exc}"


def write_cache(tokenizer, x, plot=False, workers=1, invalid_fractions=None, labels=None, saturation_fractions=None):
    if x.ndim != 3 or len(x) == 0 or workers < 1:
        raise ValueError("Expected a nonempty (records, channels, samples) array and workers >= 1")
    if invalid_fractions is not None and invalid_fractions.shape != x.shape[:2]:
        raise ValueError("invalid_fractions must have shape (records, channels)")
    if saturation_fractions is not None and saturation_fractions.shape != x.shape[:2]:
        raise ValueError("saturation_fractions must have shape (records, channels)")
    if labels is not None and len(labels) != len(x):
        raise ValueError("labels must be aligned to the input records")
    tasks = ((tokenizer, i, record, None if invalid_fractions is None else invalid_fractions[i],
              None if saturation_fractions is None else saturation_fractions[i])
             for i, record in enumerate(x))
    with ExitStack() as stack:
        pool = stack.enter_context(get_context().Pool(workers)) if workers > 1 else None
        results = pool.imap(_encode, tasks, chunksize=4) if pool else map(_encode, tasks)
        return write_encoded_cache(tokenizer, len(x), results, plot=plot, labels=labels)


def write_encoded_cache(tokenizer, size, results, plot=False, labels=None, manifest_indices=None):
    """Persist ordered (split-index, result, error) rows, compacting only failed records."""
    prime = tokenizer.tokenizer_variant != "A0"
    target = cache_directory(tokenizer.save_path, tokenizer.tokenizer_variant)
    stage = tokenizer.stage
    target.mkdir(parents=True, exist_ok=True)
    lock = target / f".{stage}.lock"
    specs = {"data": (np.float32, (tokenizer.max_len, tokenizer.token_len)),
             "in_chans": (np.int32, (tokenizer.max_len,)),
             "in_times": (np.int32, (tokenizer.max_len,))}
    if prime:
        specs["own_mask"] = (np.uint8, (tokenizer.max_len, tokenizer.token_len))
    names = {"data": "data", "in_chans": "data_in_chans", "in_times": "data_in_times",
             "own_mask": "own_mask"}

    with ExitStack() as stack:
        stack.enter_context(lock.open("x"))
        stack.callback(lock.unlink)
        # An interrupted legacy or new cache is protected just like a complete cache.
        if any(target.glob(f"{stage}_*")):
            raise FileExistsError(f"Existing split at {target}/{stage}_*; choose a fresh output path")
        # open_memmap initially creates sparse files. Detect a too-small volume
        # before touching their pages (a full disk can otherwise raise SIGBUS).
        payload = sum(int(np.prod(shape)) * np.dtype(dtype).itemsize * size
                      for dtype, shape in specs.values())
        free = disk_usage(target).free
        if free < payload:
            raise OSError(f"{target} has {free:,} free bytes; this split requires at least {payload:,}")
        staging = Path(stack.enter_context(TemporaryDirectory(prefix=f".{stage}-", dir=target)))
        arrays = {key: np.lib.format.open_memmap(
            staging / f"{stage}_{names[key]}.npy", mode="w+", dtype=dtype, shape=(size, *shape)
        ) for key, (dtype, shape) in specs.items()}
        # NFS keeps an open, unlinked mmap as a hidden .nfs file. Release
        # mappings before TemporaryDirectory attempts to unlink staged files.
        for array in arrays.values():
            stack.callback(array._mmap.close)
        indices = []
        failures = stack.enter_context((staging / f"{stage}_failures.jsonl").open("w"))
        metadata = None
        if prime:
            metadata = stack.enter_context(gzip.open(staging / f"{stage}_metadata.jsonl.gz", "wt",
                                                    encoding="utf-8", compresslevel=1))
        chosen = set(np.random.choice(size, min(5, size), replace=False)) if plot else set()
        for i, result, error in tqdm(results, total=size, desc=f"{stage} {tokenizer.tokenizer_variant}"):
            identity = {"input_index": i}
            if manifest_indices is not None:
                identity["manifest_index"] = int(manifest_indices[i])
            if error is not None:
                failures.write(json.dumps({**identity, "error": error}) + "\n")
                continue
            row = len(indices)
            for key, array in arrays.items():
                array[row] = result[key]
            if metadata is not None:
                metadata.write(json.dumps({
                    **identity, "used_lead_count": int(result["used_lead_count"]),
                    "qrs_indices": result["qrs_indices"].tolist(),
                    "baseline_offsets": result["baseline_offsets"].tolist(),
                }, separators=(",", ":")) + "\n")
            if i in chosen:
                chan = result["in_chans"]
                words = [result["data"][chan == c + 1] for c in tokenizer.used_channels]
                tokenizer.plot_qrs_segments(words, str(target / "figs"), i)
            indices.append(i)
        failures.close()
        if metadata is not None:
            metadata.close()
        if not indices:
            os.link(failures.name, target / Path(failures.name).name)
            raise ValueError(f"All records failed; see {target}/{stage}_failures.jsonl")
        # Keep the original row order, including labels if a record was skipped.
        for key, array in arrays.items():
            array.flush()
            if len(indices) != size:
                compact = staging / "compact.npy"
                np.save(compact, array[:len(indices)])
                compact.replace(staging / f"{stage}_{names[key]}.npy")
        if labels is not None:
            np.save(staging / f"{stage}_labels.npy", labels[indices])
        indices = np.asarray(indices, dtype=np.int64)
        record_indices = indices if manifest_indices is None else manifest_indices[indices]
        np.save(staging / f"{stage}_record_indices.npy", record_indices)
        if manifest_indices is not None:
            np.save(staging / f"{stage}_split_indices.npy", indices)
        # Same-filesystem links refuse replacement even if another writer appeared.
        published = []
        try:
            for file in sorted(staging.iterdir()):
                destination = target / file.name
                os.link(file, destination)
                published.append(destination)
        except BaseException:
            for file in published:
                file.unlink()
            raise
    return target
