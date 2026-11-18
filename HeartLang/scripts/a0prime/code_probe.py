"""Frozen VQ code histograms and one-vs-rest L2 probes on the LP's exact training IDs."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.a0prime.phase2_provenance import digest, identity, sha256

TASKS = {
    "cpsc2018": ("CPSC2018", "data", "CPSC2018"),
    "csn": ("CSN", "data", "CSN"),
    "ptb_super": ("PTBXL", "superdiagnostic", "superdiagnostic"),
    "ptb_sub": ("PTBXL", "subdiagnostic", "subdiagnostic"),
    "ptb_form": ("PTBXL", "form", "form"),
    "ptb_rhythm": ("PTBXL", "rhythm", "rhythm"),
}
K = 8192


def load_vq(checkpoint, device, random_seed=0, *, budget=None, random_control=False):
    import torch
    from modeling_vqhbr import vqhbr
    # Random control seeds every weight including an 8192-row unit-norm codebook;
    # switching k-means off prevents even the first inference batch fitting the control.
    torch.manual_seed(random_seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint is not None else None
    saved = state.get("args", {}) if state is not None else {}
    tiny = bool(saved.get("smoke_tiny", False) if isinstance(saved, dict) else getattr(saved, "smoke_tiny", False))
    if tiny and (budget != "smoke" or torch.device(device).type != "cpu"):
        raise ValueError("A reduced-width checkpoint is only supported in an explicitly labeled CPU smoke")
    shape = state["model"]["quantize.embedding.weight"].shape if state is not None else (K,128)
    if shape[0] != K or (not tiny and shape[1] != 128):
        raise ValueError(f"Unexpected VQ codebook shape {tuple(shape)}")
    model = vqhbr(pretrained=False, n_code=K, code_dim=shape[1], quantize_kmeans_init=False,
                  as_tokenzer=False, smoke_tiny=tiny)
    model.probe_smoke_tiny = tiny
    if state is not None and not random_control:
        model.load_state_dict(state["model"], strict=True)
        if not bool(model.quantize.embedding.initted.item()):
            raise ValueError("Checkpoint has an uninitialized codebook")
    return model.requires_grad_(False).to(device).eval()


def wave_arrays(cache, stage):
    return tuple(np.load(cache / f"{stage}_{key}.npy", mmap_mode="r")
                 for key in ("data", "data_in_chans", "data_in_times"))


def code_batches(model, arrays, indices, batch_size, device, timings=None):
    import torch
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            started = time.perf_counter()
            ix = indices[start:start+batch_size]
            wave, chans, times = [torch.from_numpy(np.asarray(a[ix])).to(device) for a in arrays]
            codes = model.get_codebook_indices(wave.float(), chans.long(), times.long())
            codes = codes.reshape(len(ix), -1).cpu().numpy()
            channels = chans.cpu().numpy()
            if timings is not None:
                # Copying the output to CPU above synchronizes the accelerator.
                timings.append({"rows":len(ix), "seconds":time.perf_counter()-started})
            yield ix, codes.astype(np.int16), channels


def timing_summary(batches):
    seconds = [r["seconds"] for r in batches]
    rows = sum(r["rows"] for r in batches)
    total = sum(seconds)
    return dict(batches=batches, count=len(batches), rows=rows, seconds=total,
                rows_per_second=rows/total if total else None, median_batch_s=float(np.median(seconds)) if seconds else None,
                p95_batch_s=float(np.percentile(seconds,95)) if seconds else None,
                timing_scope="wall: mmap input through synchronized CPU output; excludes compression")


def histogram(codes, channels, per_lead):
    """Frequency among retained real words (separately normalized per lead in the concatenated form)."""
    if codes.shape != channels.shape or np.any((channels < 0) | (channels > 12)):
        raise ValueError("Misaligned code and lead arrays")
    rows, words = np.nonzero(channels)
    k = codes[rows, words].astype(np.int64)
    if np.any((k < 0) | (k >= K)):
        raise ValueError("Invalid codebook index")
    if per_lead:
        lead = channels[rows, words].astype(np.int64) - 1
        cols = lead * K + k
        group = rows * 12 + lead
    else:
        cols, group = k, rows
    denom = np.bincount(group)[group]
    return csr_matrix((1. / denom, (rows, cols)), shape=(len(codes), K * (12 if per_lead else 1)))


def encode_sentences(model, cache, stage, rows, ids, folder, provenance, batch_size, device, timings):
    """Persist code 0..8191; 65535 means an empty sentence slot. Row indices address the input cache."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stage}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if (str(f["provenance"]) != provenance or not np.array_equal(f["rows"], rows)
                    or not np.array_equal(f["record_ids"], ids[rows])):
                raise ValueError(f"Existing code sentences have different inputs: {path}")
            return f["codes"], f["channels"]
    arrays = wave_arrays(cache, stage)
    codes = np.full((len(rows), 256), 65535, np.uint16)
    chans = np.empty_like(codes, dtype=np.uint8)
    for start, (_, words, leads) in zip(range(0, len(rows), batch_size), code_batches(model,arrays,rows,batch_size,device,timings)):
        end = start + len(words)
        kept = leads != 0
        codes[start:end][kept] = words[kept]
        chans[start:end] = leads
    temp = path.with_name(f".{stage}.{os.getpid()}.tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, record_ids=ids[rows], rows=rows, codes=codes, channels=chans,
                            time_blocks=arrays[2][rows].astype(np.uint8), provenance=provenance)
    temp.replace(path)
    return codes, chans


def ovr(train, test, labels, seed, timings=None):
    fit_seconds = predict_seconds = 0.
    prob = np.empty((test.shape[0], labels.shape[1]), np.float64)
    constant = []
    for j, y in enumerate(labels.T):
        if y.min() == y.max():
            prob[:, j] = y[0]
            constant.append(j)
        else:
            clf = LogisticRegression(C=1., penalty="l2", solver="liblinear", dual=True,
                                     random_state=seed, max_iter=2000, tol=1e-6)
            start = time.perf_counter()
            clf.fit(train, y)
            fitted = time.perf_counter()
            prob[:, j] = clf.predict_proba(test)[:, 1]
            fit_seconds += fitted - start
            predict_seconds += time.perf_counter() - fitted
    if timings is not None:
        timings.update(fit_seconds=fit_seconds, predict_seconds=predict_seconds)
    return prob, constant


def write_prediction(target, ids, truth, probability, names):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, record_ids=np.asarray(ids).astype(str), labels=np.asarray(truth, dtype=np.int8),
                            probabilities=probability, class_names=np.asarray(names).astype(str))
    tmp.replace(target)


def id_array(path):
    x = np.load(path, allow_pickle=False).astype(str)
    if x.ndim != 1 or len(set(x)) != len(x):
        raise ValueError(f"Expected unique 1-D IDs in {path}")
    return x


def gather_train(cache, subset, percentages):
    ids = id_array(cache / "train_record_ids.npy")
    lookup = {r: j for j,r in enumerate(ids)}
    chosen = {}
    for pct in percentages:
        sampled = id_array(subset / f"train_{pct}pct_ids.npy")
        rows = np.asarray([lookup[key] for key in sampled], dtype=np.int64)
        expected = np.load(subset / f"train_{pct}pct_indices.npy", allow_pickle=False)
        if not np.array_equal(rows, expected):
            raise ValueError(f"LP manifest row→ID mismatch in {subset}, {pct}%")
        chosen[pct] = rows
    union = np.unique(np.concatenate(list(chosen.values())))
    return union, {k: np.searchsorted(union, v) for k, v in chosen.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--budget", choices=["smoke", "screening", "full"], required=True)
    parser.add_argument("--variant", choices=["A0", "A0prime_v2"], required=True)
    parser.add_argument("--input-mask", choices=["own", "none"], required=True)
    parser.add_argument("--also-input-mask", choices=["own", "none"], help="Also publish this frozen-v2 diagnostic for the shared VQ")
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--subset-dir", type=Path)
    parser.add_argument("--percentages", nargs="+", type=int, choices=[1,10,100], default=[1,10,100])
    parser.add_argument("--seeds", nargs="+", type=int, choices=[0,1,2], default=[0,1,2])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    dataset, category, manifest = TASKS[args.task]
    suffix = "" if args.variant == "A0" else "_A0prime_v2"
    cache = args.cache or args.artifact_root / "caches" / f"{dataset}_QRS{suffix}" / category
    subset = args.subset_dir or args.artifact_root / "manifests/lp" / manifest
    train_rows, subsets = gather_train(cache, subset, args.percentages)
    train_y = np.load(cache / "train_labels.npy", allow_pickle=False)[train_rows]
    test_y = np.load(cache / "test_labels.npy", allow_pickle=False)
    test_ids = id_array(cache / "test_record_ids.npy")
    names = np.load(cache / "class_names.npy", allow_pickle=False).astype(str)
    if train_y.shape != (len(train_rows), len(names)) or test_y.shape != (len(test_ids),len(names)):
        raise ValueError("Mismatch between labels, IDs and class axis")
    if args.also_input_mask and args.variant != "A0prime_v2":
        parser.error("--also-input-mask is only valid for the two shared v2 VQ runs")
    runs = [args.artifact_root/"results"/f"{args.budget}_{args.variant}_{mask}"
            for mask in dict.fromkeys([args.input_mask] + ([args.also_input_mask] if args.also_input_mask else []))]
    receipt = dict(**identity(), run_config=dict(budget=args.budget,variant=args.variant,input_mask=args.input_mask,
                   task=args.task, device=args.device, batch_size=args.batch_size, C=1.0, solver="liblinear",
                   penalty="l2", dual=True, tol=1e-6, max_iter=2000, svd_or_scaling="none",
                   normalization="relative frequencies among real words globally or per lead",
                   blank_code=65535,random_encoder_seed=0,seeds=args.seeds,percentages=args.percentages),
                   subset_sha256={str(pct):{kind:sha256(subset/f"train_{pct}pct_{kind}.npy") for kind in ("indices","ids")}
                                  for pct in args.percentages},
                   cache_path=str(cache.resolve()), checkpoint=str(args.checkpoint),
                   checkpoint_sha256=sha256(args.checkpoint),
                   id_file_sha256={st:sha256(cache/f"{st}_record_ids.npy") for st in ("train","val","test")},
                   class_names_sha256=sha256(cache/"class_names.npy"), code_artifacts={}, runs={})
    all_ids={st:id_array(cache/f"{st}_record_ids.npy") for st in ("train","val","test")}
    for mode, ckpt in [("code", args.checkpoint), ("random", None)]:
        model=load_vq(args.checkpoint,args.device,budget=args.budget,random_control=ckpt is None)
        receipt["run_config"]["smoke_tiny"] = model.probe_smoke_tiny
        code_key=dict(git=receipt["git_commit"],dataset=args.task,variant=args.variant,stage_base=str(cache.resolve()),
                      smoke_tiny=model.probe_smoke_tiny, encoder=receipt["checkpoint_sha256"] if ckpt else "random:0",id_sha=receipt["id_file_sha256"],
                      subset=receipt["subset_sha256"] if args.budget=="smoke" else "all", config=receipt["tokenizer_config_sha256"],
                      source={st:{k:[(cache/f"{st}_{k}.npy").stat().st_size, (cache/f"{st}_{k}.npy").stat().st_mtime_ns]
                                  for k in ("data","data_in_chans","data_in_times")} for st in all_ids})
        cache_key=digest(code_key)
        folder=args.artifact_root/"code_sentences"/args.budget/args.variant/args.task/mode/cache_key
        by_stage={}
        encode_timing={}
        for stage,ids in all_ids.items():
            selection=train_rows if stage=="train" and args.budget=="smoke" else np.arange(len(ids))
            print(f"{mode}: {stage} {len(selection)} sentences",flush=True)
            times=[]
            codes,leads=encode_sentences(model,cache,stage,selection,ids,folder,cache_key,args.batch_size,args.device,times)
            encode_timing[stage]=dict(cache_hit=not bool(times),**timing_summary(times))
            if stage=="train" and args.budget!="smoke":
                codes,leads=codes[train_rows],leads[train_rows]
            if stage!="val":
                by_stage[stage]=[histogram(codes,leads,q) for q in (False,True)]
        del model
        receipt["code_artifacts"][mode]=dict(folder=str(folder),cache_key=code_key, encode_timing=encode_timing,
                                             sentences_sha256={st:sha256(folder/f"{st}.npz") for st in all_ids})
        for form,train,test in zip(("global","lead"),by_stage["train"],by_stage["test"]):
            method=f"{mode}_{form}"
            for pct,ix in subsets.items():
                for seed in args.seeds:
                    timing={}
                    prob,const=ovr(train[ix],test,train_y[ix],seed,timing)
                    for run in runs:
                        target=run/"predictions"/args.task/str(pct)/f"seed_{seed}"/(method+".npz")
                        write_prediction(target,test_ids,test_y,prob,names)
                    receipt["runs"][f"{method}/{pct}/{seed}"]=dict(train_n=len(ix),test_n=len(test_ids),
                                                                  constant_train_classes=names[const].tolist(), **timing)
    for run in runs:
        target=run/"probes"/f"{args.task}.json"
        target.parent.mkdir(parents=True,exist_ok=True)
        published = {**receipt, "run_config":{**receipt["run_config"], "input_mask":run.name.rsplit("_",1)[1]},
                     "frozen_vq_shared_between_input_masks":len(runs)>1}
        target.write_text(json.dumps(published,indent=2)+"\n")


if __name__ == "__main__":
    main()
