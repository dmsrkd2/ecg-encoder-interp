"""Nonfinite/corrupt inputs must not move labels or training examples between arms."""
import gzip
import json
from pathlib import Path

import numpy as np
from QRSTokenizer import QRSTokenizer
from scripts.a0prime.datasets_io import Record
from scripts.phase2.cache_data import VARIANTS, write_split


def test_paired_caches_keep_failed_row_labels_and_source_geometry(tmp_path):
    signal = np.zeros((3,12,1000), dtype=float)
    t = np.arange(1000)
    for peak in range(65, 1000, 85):
        signal += np.exp(-0.5*((t-peak)/1.9)**2)
    source = tmp_path / "train_data.npy"
    np.save(source, signal)
    ids = ["r0", "broken", "r2"]
    specs = [Record("CSN", rid, "train", str(source if i!=1 else tmp_path/"absent.npy"), prepared_index=i)
             for i,rid in enumerate(ids)]
    labels = np.asarray([[1,0],[0,1],[1,1]],dtype=np.int32)
    dirs = {v:tmp_path/v for v in VARIANTS}
    models = {v:QRSTokenizer(100,256,96,"","",list(range(12)),variant=v,
                             config={"baseline_mode":"none"} if v!="A0" else None) for v in VARIANTS}
    for d in dirs.values():d.mkdir()
    stats = write_split(dirs,models,"train",specs,np.array([3,9,15]),labels,1)
    for v,d in dirs.items():
        def field(name):
            return np.load(d / f"train_{name}.npy")
        np.testing.assert_array_equal(field("record_ids"), ids)
        np.testing.assert_array_equal(field("labels"), labels)
        np.testing.assert_array_equal(field("record_indices"), [3,9,15])
        assert stats[v]["failures"] == 1
        assert stats[v]["empty_sentences"] == 1
        assert not field("data")[1].any() and not field("own_mask")[1].any()
        assert not field("data_in_chans")[1].any() and (field("word_starts")[1] == -1).all()
        with gzip.open(d/"train_metadata.jsonl.gz","rt") as stream:
            meta = [json.loads(line) for line in stream]
        assert [r["record_id"] for r in meta] == ids and meta[1]["error"]
        n = len(meta[0]["qrs_indices"])
        assert n >= 8
        rows = np.arange(n)
        starts = field("word_starts")[0,rows]
        coords = starts[:,None] + np.arange(96)
        original = signal[0,0,np.clip(coords,0,999)]
        mask = field("own_mask")[0,rows].astype(bool)
        expected = original if v != "A0" else np.where(mask,original,0)
        np.testing.assert_array_equal(field("data")[0,rows],expected.astype(np.float32))


def test_full_legacy_overlay_with_noncontiguous_real_mimic_rows(tmp_path):
    """Exercise the production branch against the immutable A0 cache, at smoke scale."""
    import pandas as pd
    import pytest
    from scripts.a0prime.datasets_io import _mimic_manifest, _mimic_spec
    from scripts.phase2.cache_data import CORE
    from scripts.phase2.manifests import settings
    paths, phase2, original = settings(Path(__file__).resolve().parents[1] / "configs/paths.yaml")
    manifest = phase2 / "manifests/mimic/smoke_val.csv"
    if not manifest.is_file():
        pytest.skip("actual MIMIC split unavailable on this host")
    rows = pd.read_csv(manifest, dtype={"record_id":str})
    rows = rows[rows.batch==0].iloc[[0,2,-1]]
    assert np.all(np.diff(rows.source_row)>1)
    root = paths["MIMIC-IV-ECG"]["root"]
    prefix, frame = _mimic_manifest(root)
    specs = [_mimic_spec(root,prefix,row,"val") for row in frame.iloc[rows.manifest_index].itertuples(index=False)]
    legacy = tmp_path/"old"
    legacy.mkdir()
    ix = rows.manifest_index.to_numpy()
    np.save(legacy/"val_record_indices.npy", ix)
    for name in CORE:
        stored=np.load(original/"batch_0"/f"val_{name}.npy",mmap_mode="r")[rows.source_row.to_numpy()]
        np.save(legacy/f"val_{name}.npy",stored)
    dirs = {v:tmp_path/v for v in VARIANTS}
    for d in dirs.values():d.mkdir()
    models = {v:QRSTokenizer(100,256,96,"","",list(range(12)),variant=v) for v in VARIANTS}
    counts=write_split(dirs,models,"val",specs,ix,None,2,legacy=legacy)
    assert all(result["failures"] == 0 for result in counts.values())
    for name in CORE:
        path=dirs["A0"]/f"val_{name}.npy"
        assert path.is_symlink() and path.resolve() == legacy/path.name
    for d in dirs.values():
        np.testing.assert_array_equal(np.load(d/"val_record_ids.npy"),rows.record_id)


def test_changed_v2_yaml_refuses_existing_cache(tmp_path):
    import yaml
    import pytest
    from scripts.phase2.cache_provenance import receipt, require_same_recipe
    repo = Path(__file__).resolve().parents[1]
    file = tmp_path/"a0prime.yaml"
    file.write_bytes((repo/"configs/a0prime.yaml").read_bytes())
    def model():
        return {"A0prime_v2":QRSTokenizer(100,256,96,"","",list(range(12)),variant="A0prime_v2",
                                         config=yaml.safe_load(file.read_text()))}
    initial = receipt(repo,file,model())["A0prime_v2"]
    require_same_recipe({"receipt":initial},initial)
    config=yaml.safe_load(file.read_text())
    config["v2"]["recovery_gap_s"] += .1
    file.write_text(yaml.safe_dump(config))
    changed=receipt(repo,file,model())["A0prime_v2"]
    with pytest.raises(ValueError, match="recipe"):
        require_same_recipe({"receipt":initial},changed)
