"""Create ID-aligned A0/v2 research caches with original source coordinates."""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import os
import pickle
import sys
from contextlib import ExitStack
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import pandas as pd
import yaml
from QRSTokenizer import QRSTokenizer
from a0prime_tokenizer import beat_geometry
from scripts.a0prime.datasets_io import Record, SPLITS, _mimic_file, _mimic_manifest, _mimic_spec, _ptb_hr, load_record
from scripts.phase2.manifests import TASKS, settings, sha256
from scripts.phase2.cache_provenance import receipt, require_same_recipe

VARIANTS = ("A0", "A0prime_v2")
TENSORS = {"data": ((256, 96), np.float32), "data_in_chans": ((256,), np.int32),
           "data_in_times": ((256,), np.int32), "own_mask": ((256, 96), np.uint8),
           "word_starts": ((256,), np.int32)}
CORE = ("data", "data_in_chans", "data_in_times")
# The fork workers inherit only this split's read-only inputs and disjoint output rows.
STATE = {}


def word_geometry(peaks, n_samples, chans):
    geom = beat_geometry(peaks, n_samples)
    starts = np.full(256, -1, dtype=np.int32)
    mask = np.zeros((256, 96), dtype=np.uint8)
    n = np.count_nonzero(chans)
    if n:
        s, e, offset = geom[np.arange(n) % len(peaks), 2:].T
        starts[:n] = s - offset
        x = starts[:n, None] + np.arange(96)
        mask[:n] = (s[:, None] <= x) & (x < e[:, None])
    return geom, starts, mask


def _encode(i):
    spec = STATE["records"][i]
    try:
        signal = load_record(spec)
        source_error = None
    except Exception as exc:
        signal, source_error = None, f"{type(exc).__name__}: {exc}"
    outputs = {}
    for variant, arrays in STATE["arrays"].items():
        error = source_error
        meta = dict(record_id=str(spec.record_id), n_samples=0 if signal is None else int(signal.data.shape[1]),
                    input_index=i, qrs_indices=[], geometry=[], used_lead_count=0)
        try:
            if error:
                raise ValueError(error)
            token = STATE["models"][variant].tokenize_record(signal.data, signal.nan_fraction, signal.saturation_fraction)
            geom, starts, mask = word_geometry(token["qrs_indices"], signal.data.shape[1], token["in_chans"])
            if variant != "A0" and not np.array_equal(mask, token["own_mask"]):
                raise ValueError("stored geometry disagrees with tokenizer ownership")
            values = {"data": token["data"], "data_in_chans": token["in_chans"],
                      "data_in_times": token["in_times"], "word_starts": starts, "own_mask": mask}
            for name, value in values.items():
                if STATE["legacy"] and variant == "A0" and name in CORE:
                    if not np.array_equal(arrays[name][i], value, equal_nan=True):
                        raise RuntimeError("A0 tensor differs from original full cache: " + name)
                else:
                    arrays[name][i] = value
            meta.update(qrs_indices=token["qrs_indices"].tolist(), geometry=geom.tolist(),
                        used_lead_count=int(token.get("used_lead_count", 1)))
            if "baseline_offsets" in token:
                meta["baseline_offsets"] = token["baseline_offsets"].tolist()
        except Exception as exc:
            if STATE["legacy"] and variant == "A0":
                # Never mix legacy waveforms with geometry computed for a different row.
                raise RuntimeError(f"incompatible original A0 at row {i}: {exc}") from exc
            error = error or f"{type(exc).__name__}: {exc}"
            for name, array in arrays.items():
                array[i] = -1 if name == "word_starts" else 0
            meta["error"] = error
        outputs[variant] = meta
    return outputs


def write_split(dirs, models, split, records, indices, labels, workers, legacy=None):
    size = len(records)
    if size == 0:
        raise ValueError(f"empty input split {split}")
    ids = np.asarray([str(r.record_id) for r in records])
    if len(np.unique(ids)) != size or len(indices) != size or (labels is not None and len(labels) != size):
        raise ValueError("invalid row alignment before tokenization")
    refs = np.array([r.reference_bpm if r.reference_bpm is not None else np.nan for r in records])
    count = {v: dict(rows=size, failures=0, empty_sentences=0) for v in dirs}
    with ExitStack() as stack:
        STATE.clear()
        stack.callback(STATE.clear)
        STATE.update(records=records, arrays={}, models=models, legacy=legacy)
        metadata, errors = {}, {}
        for variant, dest in dirs.items():
            arrays = {}
            STATE["arrays"][variant] = arrays
            for name, (shape, dtype) in TENSORS.items():
                file = dest / f"{split}_{name}.npy"
                if legacy and variant == "A0" and name in CORE:
                    file.symlink_to((legacy / file.name).resolve(strict=True))
                    array = np.load(file, mmap_mode="r")
                    if array.shape != (size, *shape) or array.dtype != dtype:
                        raise ValueError(f"incorrect legacy dimensions/dtype: {file}")
                else:
                    array = np.lib.format.open_memmap(file, mode="w+", dtype=dtype, shape=(size, *shape))
                arrays[name] = array
                stack.callback(array._mmap.close)
            np.save(dest / f"{split}_record_ids.npy", ids)
            np.save(dest / f"{split}_record_indices.npy", indices)
            np.save(dest / f"{split}_heart_rate.npy", refs)
            if labels is not None:
                np.save(dest / f"{split}_labels.npy", labels)
            metadata[variant] = stack.enter_context(gzip.open(dest / f"{split}_metadata.jsonl.gz", "wt", compresslevel=1))
            errors[variant] = stack.enter_context((dest / f"{split}_failures.jsonl").open("w"))
            count[variant].update(ids_sha256=sha256(dest / f"{split}_record_ids.npy"))
        if legacy and not np.array_equal(indices, np.load(legacy / f"{split}_record_indices.npy")):
            raise ValueError("full split manifest and legacy A0 cache row order differ")
        pool = stack.enter_context(mp.get_context("fork").Pool(workers)) if workers > 1 else None
        results = pool.imap(_encode, range(size), chunksize=16) if pool else map(_encode, range(size))
        for i, outputs in enumerate(results):
            for variant, meta in outputs.items():
                if not meta["qrs_indices"]:
                    count[variant]["empty_sentences"] += 1
                if meta.get("error"):
                    count[variant]["failures"] += 1
                    errors[variant].write(json.dumps(dict(row=i, record_id=meta["record_id"], error=meta["error"])) + "\n")
                metadata[variant].write(json.dumps(meta, separators=(",", ":")) + "\n")
        for variant in dirs:
            for array in STATE["arrays"][variant].values():
                array.flush()
    return count


def build_group(root, group, destinations, sources, models, workers, receipts, classes=None, legacy=None):
    root.mkdir(parents=True, exist_ok=True)
    present = {}
    for variant, dest in destinations.items():
        if dest.exists():
            marker = dest / "cache_summary.json"
            if not marker.is_file():
                raise FileExistsError(f"incomplete destination exists: {dest}")
            found = json.loads(marker.read_text())
            require_same_recipe(found, receipts[variant])
            for split, (records, ix, labels) in sources.items():
                if not (np.array_equal(np.load(dest / f"{split}_record_ids.npy"), [r.record_id for r in records])
                        and np.array_equal(np.load(dest / f"{split}_record_indices.npy"), ix)):
                    raise ValueError(f"existing cache belongs to a different input cohort: {dest}/{split}")
                if labels is not None and not np.array_equal(labels, np.load(dest / f"{split}_labels.npy")):
                    raise ValueError(f"existing labels differ: {dest}/{split}")
            if found["variant"] != variant:
                raise ValueError(f"wrong existing cache variant: {dest}")
            present[variant] = found
    missing = {v: path for v, path in destinations.items() if v not in present}
    if not missing:
        print(group, "already complete", flush=True)
        return
    required = sum(len(rows[0]) for rows in sources.values()) * sum(
        sum(np.prod(shape)*np.dtype(dtype).itemsize for key, (shape, dtype) in TENSORS.items()
            if not (legacy and v == "A0" and key in CORE)) for v in missing)
    if disk_usage(root).free < required:
        raise OSError(f"Insufficient disk for {group}: {required} bytes plus metadata")
    with TemporaryDirectory(prefix=".paired-cache-", dir=root) as tmp:
        stage = {v: Path(tmp)/v for v in missing}
        summaries = {v: dict(group=group, variant=v, splits={}, receipt=receipts[v]) for v in missing}
        for dest in stage.values():
            dest.mkdir()
            if classes is not None:
                np.save(dest / "class_names.npy", np.asarray(classes, dtype=str))
        for split, (records, indices, labels) in sources.items():
            counts = write_split(stage, models, split, records, indices, labels, workers, legacy)
            for v, stats in counts.items():
                summaries[v]["splits"][split] = stats
            print(group, split, counts, flush=True)
        for v, dest in missing.items():
            (stage[v] / "cache_summary.json").write_text(json.dumps(summaries[v], indent=2)+"\n")
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.rename(stage[v], dest)


def families(root, dataset, group):
    return {v:root/(dataset+"_QRS"+("" if v=="A0" else "_"+v))/group for v in VARIANTS}


def downstream(paths, root, args, models):
    for task in args.tasks:
        dataset, category = TASKS[task]
        options = paths[dataset]
        data = options["prepared"] / category
        if dataset == "PTB-XL":
            with (data / "mlb.pkl").open("rb") as f:
                classes = pickle.load(f).classes_
            refs = _ptb_hr(options)
        else:
            prefix, offset = ("icbeb", 7) if dataset == "CPSC2018" else ("chapman", 3)
            with (SPLITS / dataset / f"{prefix}_train.csv").open() as f:
                classes = next(csv.reader(f))[offset:]
            refs = {}
        sources = {}
        for split in ("train", "val", "test"):
            ids = np.load(data/f"{split}_record_ids.npy").astype(str)
            file = str(data/f"{split}_data.npy")
            records = [Record(dataset,rid,split,file,refs.get(int(rid)) if refs else None,prepared_index=i)
                       for i,rid in enumerate(ids)]
            labels = np.load(data/f"{split}_labels.npy", allow_pickle=True).astype(np.int32)
            if labels.shape != (len(records),len(classes)):
                raise ValueError(f"class/label mismatch: {data} {split}")
            sources[split] = (records, np.arange(len(records)), labels)
        corpus = "PTBXL" if dataset == "PTB-XL" else dataset
        base = root/"caches"
        build_group(base,task,families(base,corpus,category),sources,models,args.workers,args.receipts,classes)


def mimic(options, root, legacy, args, models):
    base = root/"caches"/args.scope
    raw = options["root"]
    prefix, frame = _mimic_manifest(raw)
    tables = {s:pd.read_csv(root/"manifests/mimic"/f"{args.scope}_{s}.csv",dtype={"record_id":str})
              for s in ("train","val")}
    selected = set().union(*(set(t.record_id) for t in tables.values()))
    refs = {}
    measurement = options.get("measurements")
    with (measurement.open("rb") if measurement else _mimic_file(raw,prefix+"machine_measurements.csv")) as f:
        for chunk in pd.read_csv(f,usecols=["study_id","rr_interval"],dtype={"study_id":str},chunksize=50000):
            valid=chunk[chunk.study_id.isin(selected) & chunk.rr_interval.between(0,29999,inclusive="neither")]
            refs.update(zip(valid.study_id,60000/valid.rr_interval))
    for b in sorted(set(tables["train"].batch)):
        group = f"batch_{b}"
        sources = {}
        for split, table in tables.items():
            rows = table[table.batch==b]
            ix = rows.manifest_index.to_numpy()
            manifest = frame.iloc[ix]
            if (not np.array_equal(rows.record_id,manifest.study_id)
                    or not np.array_equal(rows.cache_row, np.arange(len(ix)))):
                raise ValueError("MIMIC manifest ID or physical row mismatch")
            records=[_mimic_spec(raw,prefix,r,split,refs.get(r.study_id)) for r in manifest.itertuples(index=False)]
            sources[split]=(records,ix,None)
        build_group(base,group,families(base,"MIMIC-IV",group),sources,models,args.workers,args.receipts,
                    legacy=legacy/group if args.scope=="full" else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",choices=("mimic","downstream"))
    p.add_argument("--scope",choices=("smoke","full"),default="smoke")
    p.add_argument("--tasks",nargs="+",choices=TASKS,default=list(TASKS))
    p.add_argument("--paths",type=Path,default=ROOT/"configs/paths.yaml")
    p.add_argument("--config",type=Path,default=ROOT/"configs/a0prime.yaml")
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if args.workers<1:
        p.error("--workers must be positive")
    paths,root,legacy=settings(args.paths)
    config=yaml.safe_load(args.config.read_text())
    models={v:QRSTokenizer(100,256,96,"","",list(range(12)),tokenizer_variant=v,
                           config=config if v!="A0" else None) for v in VARIANTS}
    args.receipts = receipt(ROOT, args.config, models)
    if args.source=="mimic":
        mimic(paths["MIMIC-IV-ECG"],root,legacy,args,models)
    else:
        downstream(paths,root,args,models)


if __name__=="__main__":
    main()
