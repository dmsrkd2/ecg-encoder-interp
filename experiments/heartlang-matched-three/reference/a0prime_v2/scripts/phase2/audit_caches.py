"""Check split/ID/label/geometry metadata alignment for every published cache row."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.phase2.manifests import TASKS, settings, sha256


def check_rows(folder, split, ids, indices, labels=None, legacy=None, source_rows=None):
    def arr(key):
        return np.load(folder/f"{split}_{key}.npy", mmap_mode="r")
    expected_ids = np.asarray(ids,dtype=str)
    assert np.array_equal(arr("record_ids"), expected_ids)
    assert np.array_equal(arr("record_indices"), indices)
    label_sha = None
    if labels is not None:
        assert np.array_equal(arr("labels"),labels)
        label_sha = sha256(folder/f"{split}_labels.npy")
    chans = arr("data_in_chans")
    starts = arr("word_starts")
    assert chans.shape == starts.shape == (len(ids),256)
    assert arr("own_mask").shape == arr("data").shape == (len(ids),256,96)
    times = arr("data_in_times")
    failed, empty, n = 0,0,0
    with gzip.open(folder/f"{split}_metadata.jsonl.gz","rt") as f:
        for i,line in enumerate(f):
            meta=json.loads(line)
            assert meta["record_id"]==str(ids[i]) and meta["input_index"]==i
            peaks=np.asarray(meta["qrs_indices"],dtype=int)
            geom=np.asarray(meta["geometry"],dtype=int).reshape(-1,5)
            assert len(peaks)==len(geom)
            words=min(256,len(peaks)*12)
            assert np.count_nonzero(chans[i])==words
            if words:
                lead,beat=np.divmod(np.arange(words),len(peaks))
                assert np.array_equal(chans[i,:words],lead+1)
                assert np.array_equal(times[i,:words],peaks[beat]//100+1)
                assert np.array_equal(starts[i,:words],geom[beat,2]-geom[beat,4])
            assert not chans[i,words:].any() and np.all(starts[i,words:]==-1)
            empty += words==0
            failed += bool(meta.get("error"))
            n+=1
    assert n == len(ids)
    if legacy is not None:
        for key in ("data","data_in_chans","data_in_times"):
            before=np.load(legacy/f"{split}_{key}.npy",mmap_mode="r")[source_rows]
            after=arr(key)
            assert before.dtype==after.dtype and before.tobytes()==after.tobytes()
    summary=json.loads((folder/"cache_summary.json").read_text())["splits"][split]
    assert (n, failed, empty)==(summary["rows"],summary["failures"],summary["empty_sentences"])
    return dict(summary, labels_sha256=label_sha)


def audit(paths, root, legacy, mode):
    results={}
    if mode in ("all","downstream"):
        for task,(dataset,category) in TASKS.items():
            prep=paths[dataset]["prepared"]/category
            corpus="PTBXL" if dataset=="PTB-XL" else dataset
            for variant,suffix in (("A0",""),("A0prime_v2","_A0prime_v2")):
                folder=root/"caches"/(corpus+"_QRS"+suffix)/category
                results[f"{task}/{variant}"]={}
                for split in ("train","val","test"):
                    ids=np.load(prep/f"{split}_record_ids.npy").astype(str)
                    labels=np.load(prep/f"{split}_labels.npy",allow_pickle=True)
                    results[f"{task}/{variant}"][split]=check_rows(folder,split,ids,np.arange(len(ids)),labels)
                    assert len(np.load(folder/"class_names.npy"))==labels.shape[1]
                    if split=="train":
                        for percent in (1,10,100):
                            p=root/"manifests/lp"/task
                            row=np.load(p/f"train_{percent}pct_indices.npy")
                            assert np.array_equal(ids[row],np.load(p/f"train_{percent}pct_ids.npy"))
    if mode in ("all","smoke"):
        sets={}
        for split in ("train","val"):
            table=pd.read_csv(root/"manifests/mimic"/f"smoke_{split}.csv",dtype={"record_id":str})
            sets[split]=set(table.record_id)
            for b, rows in table.groupby("batch"):
                group=f"batch_{b}"
                for variant,suffix in (("A0",""),("A0prime_v2","_A0prime_v2")):
                    folder=root/"caches/smoke"/("MIMIC-IV_QRS"+suffix)/group
                    stats=check_rows(folder,split,rows.record_id.to_numpy(),rows.manifest_index,
                                     legacy=legacy/group if variant=="A0" else None,
                                     source_rows=rows.source_row.to_numpy())
                    results.setdefault(f"mimic/{variant}/{group}",{})[split]=stats
        assert len(sets["train"])==450 and len(sets["val"])==50 and sets["train"].isdisjoint(sets["val"])
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--paths",type=Path,default=ROOT/"configs/paths.yaml")
    p.add_argument("--mode",choices=("smoke","downstream","all"),default="all")
    args=p.parse_args()
    paths,root,legacy=settings(args.paths)
    stats=audit(paths,root,legacy,args.mode)
    output=root/f"cache_audit_{args.mode}.json"
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(stats,indent=2)+"\n");tmp.replace(output)
    print(output,len(stats),"groups checked")
