"""Patient-disjoint original-A0 manifests and waveform-only concept extraction."""
import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rank(domain, value):
    return int.from_bytes(hashlib.sha256(f"{domain}|0|{value}".encode()).digest(), "big")


def upstream(repo):
    # Import the project's read-only raw MIMIC reader, never its v2 detector.
    sys.path.insert(0, str(Path(repo).resolve()))
    from scripts.a0prime import datasets_io
    return datasets_io


def waveform_index(io, archive):
    z = io._zip(archive)
    member, = [n for n in z.NameToInfo if n.rsplit("/", 1)[-1] == "record_list.csv"]
    with z.open(member) as f:
        rows = pd.read_csv(f, usecols=["study_id", "subject_id", "path"], dtype=str)
    rows["path"] = member[:-len("record_list.csv")] + rows.path.str.removeprefix("./")
    return rows


def make_manifests(args):
    out = args.out
    repo = upstream(args.reference_repo)
    records = waveform_index(repo, args.archive)
    official = pd.read_csv(args.full_train, dtype={"record_id": str})
    if len(official) != 720031 or official.record_id.duplicated().any():
        raise ValueError("Unexpected original HeartLang train manifest")
    df = official.rename(columns={"record_id": "study_id"}).merge(records, on="study_id", validate="one_to_one")
    if len(df) != len(official):
        raise ValueError("Unmatched train records")
    previous = pd.read_csv(args.old_cohort, dtype=str, usecols=["subject_id","record_id"])
    if len(previous) != 20000 or previous.subject_id.isna().any() or previous.record_id.duplicated().any():
        raise ValueError("Invalid previous cohort")
    df = df.loc[~df.subject_id.isin(previous.subject_id)].copy()
    group = {p:rank("axis-study-v1", p) % 100 for p in df.subject_id.unique()}
    df["partition"] = pd.cut(df.subject_id.map(group), [-1,79,89,99], labels=["fit","select","check"])
    df["screen_rank"] = [rank("axis-screen", s) for s in df.study_id]
    members = {}
    subject_sets = []
    counts = {}
    for part, limit in [("fit",16000),("select",2000),("check",2000)]:
        pool = df[df.partition == part]
        sample = pool.sort_values("screen_rank").iloc[:limit]
        assert len(sample) == limit
        members[part] = sample
        subject_sets.append(set(pool.subject_id))
        counts[part] = {"records": len(sample), "patients": sample.subject_id.nunique()}
    assert all(subject_sets[i].isdisjoint(subject_sets[j]) for i in range(3) for j in range(i))
    pool = df[(df.partition == "fit") & ~df.study_id.isin(members["fit"].study_id)].copy()
    pool["teacher_rank"] = [rank("axis-teacher", s) for s in pool.study_id]
    teacher = pd.concat([members["fit"], pool.sort_values("teacher_rank").iloc[:80004-len(members["fit"])]])
    assert len(teacher) == 80004
    members["teacher"] = teacher
    members["backbone"] = df[(df.partition == "fit") & ~df.subject_id.isin(teacher.subject_id)]
    hashes = {}
    cols = ["study_id","subject_id","path","batch","cache_row","manifest_index"]
    for name, frame in members.items():
        path = out / (name + ".csv")
        tmp = path.with_suffix(".csv.tmp")
        frame.to_csv(tmp, columns=cols, index=False)
        os.replace(tmp, path)
        hashes[name] = digest(path)
        counts[name] = {"records":len(frame),"patients":frame.subject_id.nunique()}
    receipt = dict(counts=counts, hashes=hashes, source_train_sha256=digest(args.full_train),
                   excluded_manifest_sha256=digest(args.old_cohort), seed=0, profile="A0",
                   protocol_sha256=digest(args.protocol))
    (out/"manifests.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt),flush=True)


def align(reference, detected, tolerance=3):
    """One-to-one chronological assignment. Return one index per reference R."""
    result = np.full(len(reference), -1, int)
    i = j = 0
    while i < len(reference) and j < len(detected):
        if detected[j] < reference[i] - tolerance:
            j += 1
        elif detected[j] > reference[i] + tolerance:
            i += 1
        else:
            result[i] = j
            i += 1
            j += 1
    return result


def pack_measurements(feat, index=None):
    keys = ["shared","rel","shared_opportunity","rel_opportunity"]
    if index is None:
        return {key:feat[key] for key in keys}
    valid = index >= 0
    mapped = {}
    for key in keys:
        a = feat[key]
        field = np.zeros((len(index), a.shape[1]), dtype=a.dtype)
        if key in ("shared","rel"):
            field.fill(np.nan)
        field[valid] = a[index[valid]]
        mapped[key] = field
    return mapped


def do_record(row):
    from wfdb import processing
    from axis_vq.mimic_concepts import extract
    rid, subject, path, batch, cache_row, manifest_index = row
    spec = IO.Record("MIMIC-IV-ECG",rid,"train",path,archive=str(ARCHIVE))
    sig = IO.load_record(spec).data
    def peaks(wave):
        return np.asarray(processing.xqrs_detect(sig=wave[0], fs=100, verbose=False), dtype=int)
    r = peaks(sig)
    base = extract(sig,r)
    shape = (256,96)
    # A0 geometry only; no v2 timing, no re-estimation from coarse in_times.
    from a0prime_tokenizer import beat_geometry
    geo = beat_geometry(r, sig.shape[1],96)
    cache = CACHE / f"batch_{batch}"
    if batch not in ARRAYS:
        ARRAYS[batch] = [np.load(cache/("train_"+k+".npy"), mmap_mode="r") for k in
                         ("data","data_in_chans","data_in_times","record_indices")]
    stored, channels, times, indices = [arr[cache_row] for arr in ARRAYS[batch]]
    if int(indices) != manifest_index or stored.shape != shape:
        raise ValueError("A0 cache row identity/shape mismatch")
    count = min(len(r)*12,256)
    expected_ch = np.zeros(256, dtype=int); expected_time = expected_ch.copy()
    beat = np.arange(count) % max(len(r),1)
    lead = np.arange(count) // max(len(r),1)
    expected_ch[:count] = lead + 1; expected_time[:count] = r[beat]//100+1
    if not (np.array_equal(expected_ch, channels) and np.array_equal(expected_time, times)):
        raise ValueError("Original A0 channels/timing differ")
    implied = np.zeros(shape,dtype=stored.dtype)
    if count:
        start, stop, offset = geo[beat,2:].T
        idx = start[:,None] - offset[:,None] + np.arange(96)
        own = (idx >= start[:,None]) & (idx < stop[:,None])
        implied[:count] = np.where(own, sig[lead[:,None],np.clip(idx,0,sig.shape[1]-1)],0)
    if not np.array_equal(implied, stored, equal_nan=True):
        raise ValueError("Raw reader did not reproduce original A0 cache values")
    result = dict(study_id=rid, subject_id=subject, batch=batch, cache_row=cache_row,
                  peaks=r.astype('int16'),geometry=geo.astype('int16'),base=pack_measurements(base))
    if REPLICATES:
        noise = np.random.default_rng(rank("axis-noise",rid) % (2**64)).normal(size=sig.shape)
        rms = np.sqrt(np.mean(sig*sig,axis=1,keepdims=True))
        noise_rms = np.sqrt(np.mean(noise*noise,axis=1,keepdims=True))
        noisy = sig + rms/(10**1.5) * noise/noise_rms
        shifted = np.concatenate([sig[:,:1],sig[:,:-1]],axis=1)
        for key, wave, shift in [("noise",noisy,0),("shift",shifted,1)]:
            rp = peaks(wave)
            result[key] = pack_measurements(extract(wave,rp), align(r+shift,rp))
    return result


def measure(args):
    global IO, ARCHIVE, CACHE, ARRAYS, REPLICATES
    IO=upstream(args.reference_repo); ARCHIVE=args.archive; CACHE=args.cache; ARRAYS={}
    REPLICATES=args.replicates
    IO._zip(ARCHIVE)
    df = pd.read_csv(args.manifest,dtype={"study_id":str,"subject_id":str})
    rows = list(df.itertuples(index=False,name=None))
    if args.limit:
        rows = rows[:args.limit]
    target = args.output
    if target.exists():
        raise FileExistsError(target)
    tmp = target.with_suffix(".partial")
    with mp.get_context("fork").Pool(args.workers) as pool, gzip.open(tmp,"wb",compresslevel=1) as stream:
        for n, item in enumerate(pool.imap(do_record,rows,chunksize=8),1):
            pickle.dump(item,stream,protocol=4)
            if n%250==0 or n==len(rows):
                print(f"{target.name} {n}/{len(rows)}",flush=True)
    os.replace(tmp,target)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("action",choices=["manifest","measure"])
    p.add_argument("--reference-repo",type=Path,required=True)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--full-train",type=Path); p.add_argument("--old-cohort",type=Path)
    p.add_argument("--protocol",type=Path)
    p.add_argument("--manifest",type=Path); p.add_argument("--cache",type=Path)
    p.add_argument("--output",type=Path); p.add_argument("--workers",type=int,default=8)
    p.add_argument("--limit",type=int); p.add_argument("--replicates",action="store_true")
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.action=="manifest": make_manifests(args)
    else: measure(args)


if __name__=="__main__":
    main()
