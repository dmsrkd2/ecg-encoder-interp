"""Evaluate code use and consecutive same-lead beat codes on a paired training manifest."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a0prime.phase2_provenance import identity, sha256
from scripts.a0prime.code_probe import K, code_batches, id_array, load_vq, wave_arrays, timing_summary


def manifest_rows(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len({row["record_id"] for row in rows}):
        raise ValueError("duplicate manifest IDs")
    return rows


def metadata(cache, selected):
    wanted = {i: rid for i, rid in selected}
    ids = id_array(cache / "train_record_ids.npy")
    indices = np.array([i for i,_ in selected])
    if any(ids[i] != rid for i,rid in selected) or len(wanted) != len(indices):
        raise ValueError(f"manifest and cache IDs do not match at {cache}")
    peaks = {}
    with gzip.open(cache / "train_metadata.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            if i in wanted:
                row = json.loads(line)
                if str(row["record_id"]) != wanted[i]:
                    raise ValueError("metadata record ID mismatch")
                peaks[i] = np.array(row["qrs_indices"], dtype=np.int64)
                if len(peaks) == len(wanted):
                    break
    if len(peaks) != len(wanted):
        raise ValueError("Missing QRS lists")
    return peaks


def stable_rr(peaks):
    return len(peaks) >= 3 and bool(np.all(np.abs(np.diff(peaks, n=2)) < 5))


def consecutive_counts(codes, chans):
    valid = (chans[:, 1:] == chans[:, :-1]) & (chans[:, 1:] != 0)
    return int(np.sum(valid & (codes[:, 1:] == codes[:, :-1]))), int(valid.sum())


def code_summary(counts):
    p = counts[counts > 0] / max(1, counts.sum())
    return dict(real_words=int(counts.sum()), used_codes=int(len(p)), codebook_size=K,
                perplexity=float(np.exp(-np.sum(p * np.log(p)))) if len(p) else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--budget", choices=["smoke","screening","full"], required=True)
    parser.add_argument("--a0-checkpoint", type=Path, required=True)
    parser.add_argument("--v2-checkpoint", type=Path, required=True)
    parser.add_argument("--a0-cache", type=Path, required=True, help="Parent containing paired enriched batch_i caches")
    parser.add_argument("--v2-cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--row-column", choices=["cache_row","source_row"], default="cache_row")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    manifests = args.artifact_root / "manifests/mimic"
    target = args.manifest or manifests / ("smoke_train.csv" if args.budget == "smoke" else "intrinsic_train.csv")
    val = args.val_manifest or manifests / ("smoke_val.csv" if args.budget == "smoke" else "full_val.csv")
    rows = manifest_rows(target)
    validation = {r["record_id"] for r in manifest_rows(val)}
    if validation.intersection(r["record_id"] for r in rows):
        raise ValueError("Intrinsic set overlaps VQ validation IDs")
    if len(rows) != (450 if args.budget == "smoke" else 10000):
        raise ValueError("Wrong intrinsic cohort size")
    groups = defaultdict(list)
    for r in rows:
        batch = str(r["batch"]).removeprefix("batch_")
        groups["batch_" + batch].append((int(r[args.row_column]), r["record_id"]))
    masks = {}
    for batch, selected in groups.items():
        q = metadata(args.v2_cache / batch, selected)
        masks[batch] = {i: stable_rr(peaks) for i,peaks in q.items()}
    for variant, root, ckpt, suffixes in [("A0",args.a0_cache,args.a0_checkpoint,["none"]),
                                         ("A0prime_v2",args.v2_cache,args.v2_checkpoint,["none","own"])]:
        model = load_vq(ckpt,args.device,budget=args.budget)
        all_codes, stable_codes = np.zeros(K,np.int64), np.zeros(K,np.int64)
        equal = adjacent = truncated = stable_n = 0
        batch_times = []
        for batch, selected in groups.items():
            folder = root/batch
            lists = metadata(folder,selected)
            truncated += sum(12*len(p)>256 for p in lists.values())
            indices = np.array([i for i,r in selected])
            for idx, codes, chans in code_batches(model, wave_arrays(folder,"train"), indices,args.batch_size,args.device,batch_times):
                kept = chans != 0
                all_codes += np.bincount(codes[kept],minlength=K)
                is_stable = np.array([masks[batch][i] for i in idx], dtype=bool)
                stable_n += int(is_stable.sum())
                stable_codes += np.bincount(codes[kept & is_stable[:,None]],minlength=K)
                n,d = consecutive_counts(codes[is_stable],chans[is_stable])
                equal += n
                adjacent += d
        info = dict(**identity(),variant=variant, checkpoint=str(ckpt), checkpoint_sha256=sha256(ckpt),
                    config=dict(budget=args.budget,smoke_tiny=model.probe_smoke_tiny,batch_size=args.batch_size,device=args.device,row_column=args.row_column,
                                adjacent_rr_cutoff_ms=50,criterion="all absolute consecutive RR differences <50 ms; at least 3 beats",
                                K=K), manifest=str(target), manifest_sha256=sha256(target),val_ids_sha256=sha256(val),
                    stage_ids_sha256={name:sha256(root/name/"train_record_ids.npy") for name in groups},
                    vq_inference_timing=timing_summary(batch_times), records=len(rows), vq_val_overlap=0, stable_records=stable_n, adjacent_equal=equal, adjacent_pairs=adjacent,
                    adjacent_match_rate=equal/adjacent if adjacent else None, all_records=code_summary(all_codes),
                    stable_records_codes=code_summary(stable_codes), truncated_sentences=truncated,
                    truncated_fraction=truncated/len(rows))
        for suffix in suffixes:
            output = args.artifact_root/"results"/f"{args.budget}_{variant}_{suffix}"/"intrinsic.json"
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_text(json.dumps(dict(info,input_mask=suffix,vq_shared_between_input_masks=len(suffixes)>1),
                                         indent=2)+"\n")
        print(json.dumps(info),flush=True)
        del model


if __name__ == "__main__":
    main()
