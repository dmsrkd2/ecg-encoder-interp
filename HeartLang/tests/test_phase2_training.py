from pathlib import Path

import numpy as np
import pytest
import torch

from utils.phase2_training import Phase2Corpus, add_leakage, check_arm, owned_reconstruction


def test_owned_mse_weights_words_equally_and_preserves_empty_word():
    # First word owns one sample (error 4), second owns 2 (mean 5), last is
    # a sentence padding word (original full MSE 9). Context has no gradient.
    rec = torch.tensor([[[2., 100.], [1., 3.], [3., 3.]]],requires_grad=True)
    mask = torch.tensor([[[1,0],[1,1],[0,0]]],dtype=torch.uint8)
    loss = owned_reconstruction(rec,torch.zeros_like(rec),mask)
    assert loss.item() == 6.
    loss.backward()
    assert rec.grad[0,0,1].item() == 0.
    assert torch.all(rec.grad[0,2] != 0)


def test_leakage_tracks_true_mask_and_physical_lead_not_values():
    # Two lead-I words at samples 0..3 and 2..5. The masked first word owns
    # samples 1,2,3. Only the second's borrowed 2,3 leak; lead-II does not.
    starts = np.array([0,2,0,-1])
    owned = np.array([[0,1,1,1],[0,0,1,1],[1,1,1,1],[0,0,0,0]],dtype=bool)
    chans = np.array([1,1,2,0])
    support=(starts,owned,chans,80.)
    for variant,mode,expected in [("A0prime_v2","none",[3,2,2]),("A0prime_v2","own",[3,2,0]),
                                  ("A0","none",[3,0,0])]:
        counts=np.zeros((6,3),dtype=int)
        add_leakage(counts,support,[True,False,False,False],variant,mode,n_samples=6)
        np.testing.assert_array_equal(counts[2],expected)
    with pytest.raises(ValueError):
        check_arm("A0","own")


def test_shard_manifest_selects_actual_ids_and_rows(tmp_path):
    folder=tmp_path/"batch_3"
    folder.mkdir()
    for name,values in {"data":np.arange(3)[:,None,None], "data_in_chans":np.ones((3,1)),
                        "data_in_times":np.ones((3,1)), "record_ids":np.array(["A","B","C"])}.items():
        np.save(folder/f"val_{name}.npy",values)
    manifest=tmp_path/"rows.csv"
    manifest.write_text("batch,source_row,cache_row,record_id\n3,2,0,C\n3,0,1,A\n")
    data=Phase2Corpus([folder],"val",manifest=manifest)
    assert [int(data[i][0].item()) for i in range(len(data))]==[2,0]
    with pytest.raises(ValueError,match="Manifest IDs differ"):
        Phase2Corpus([folder],"val",manifest=manifest,manifest_row="cache_row")
    (folder/"val_record_ids.npy").unlink()
    with pytest.raises(FileNotFoundError,match="verify manifest IDs"):
        Phase2Corpus([folder],"val",manifest=manifest)
    assert len(Phase2Corpus([folder],"val")) == 3


def test_codebook_ema_accumulates_one_effective_update():
    import copy
    from utils.norm_ema_quantizer import NormEMAVectorQuantizer
    torch.manual_seed(3)
    full=NormEMAVectorQuantizer(8,4,.25,kmeans_init=False)
    micro=copy.deepcopy(full)
    x=torch.randn(4,3,4)
    full(x)
    original=micro.embedding.weight.clone()
    micro.update_after_forward=False
    micro(x[:2])
    torch.testing.assert_close(micro.embedding.weight,original)
    micro.update_after_forward=True
    micro(x[2:])
    torch.testing.assert_close(micro.embedding.weight,full.embedding.weight)
    torch.testing.assert_close(micro.cluster_size,full.cluster_size)


def test_reject_crossed_checkpoint_and_cache_modes(tmp_path):
    from types import SimpleNamespace
    from utils.phase2_training import check_checkpoint_arm, variant_cache_path, verify_cache_variant
    task=tmp_path/"PTBXL_QRS"/"superdiagnostic"
    sibling=tmp_path/"PTBXL_QRS_A0prime_v2"/"superdiagnostic"
    assert variant_cache_path(task,"A0prime_v2") == sibling
    assert variant_cache_path(task,"A0") == task
    with pytest.raises(ValueError):
        variant_cache_path(sibling,"A0")
    (tmp_path/"cache_summary.json").write_text('{"variant":"A0"}')
    with pytest.raises(ValueError,match="uses A0"):
        verify_cache_variant(tmp_path,"A0prime_v2")
    with pytest.raises(ValueError):
        check_checkpoint_arm({"args":SimpleNamespace(tokenizer_variant="A0prime_v2",input_mask="none")},
                             "A0prime_v2","own")


def test_legacy_and_explicit_shard_selection(tmp_path, monkeypatch):
    from utils.phase2_training import mimic_cache_folders
    monkeypatch.chdir(tmp_path)
    root=Path("datasets/ecg_datasets/MIMIC-IV_QRS")
    for i in range(8):
        (root/f"batch_{i}").mkdir(parents=True)
    def numbers(path=None,manifest=None):
        folders, = mimic_cache_folders(path,None,"A0",manifest)
        return [int(folder.name.split("_")[-1]) for folder in folders]
    assert numbers() == [0,2,3,4,5,6,7]
    assert numbers(root) == list(range(8))
    assert numbers(manifest="selection.csv") == list(range(8))


def test_label_validation_preserves_original_probe_initialization_rng():
    from torch.utils.data import DataLoader, TensorDataset
    from utils.utils import check_dataset_labels

    labels = torch.tensor([[1, 0], [0, 0], [1, 0]])
    split = TensorDataset(torch.zeros(3, 2, 4), labels)
    split.labels = labels
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for _ in range(2):  # historical validation + test checks before constructing the head
            full_batch, = DataLoader(split, batch_size=len(split))
            assert torch.equal(full_batch[1], labels)
        expected = torch.nn.Linear(768, 5).weight.detach().clone()
        torch.manual_seed(0)
        for _ in range(2):
            assert check_dataset_labels(split) == [1]
        torch.testing.assert_close(torch.nn.Linear(768, 5).weight, expected, rtol=0, atol=0)
