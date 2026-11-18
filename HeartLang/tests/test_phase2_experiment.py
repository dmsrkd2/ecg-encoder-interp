from types import SimpleNamespace
import json

import pytest
import torch

from scripts.a0prime.experiment import batch_geometry, epochs, expected_checkpoint, probe_source, run_id


def test_effective_batches_match_reference_and_small_lp_subsets():
    assert batch_geometry(512, 8, 64, 100000) == dict(effective_batch=512, world=8, microbatch=64, accumulation=1)
    assert batch_geometry(512, 1, 64, 80004)["accumulation"] == 8
    small = batch_geometry(256, 2, 64, 49)
    assert small["effective_batch"] == 32 == small["world"] * small["microbatch"] * small["accumulation"]


def test_screening_epochs_and_v2_checkpoint_sharing():
    a = SimpleNamespace(replay_backbone=None, smoke=False, budget="screening", variant="A0prime_v2", input_mask="own")
    assert [epochs(a,stage) for stage in ("vqhbr","pretrain","linprobe")] == [(20,2),(40,1),(100,10)]
    assert run_id(a, "vqhbr") == "screening_A0prime_v2_none"
    assert run_id(a, "pretrain") == "screening_A0prime_v2_own"


@pytest.mark.parametrize("variant,input_mask", [("A0", "none"), ("A0prime_v2", "own")])
def test_epoch30_probe_uses_full_checkpoint_and_separate_outputs(tmp_path, variant, input_mask):
    a = SimpleNamespace(root=tmp_path, replay_backbone=None, smoke=False, budget="full",
                        variant=variant, input_mask=input_mask, pretrain_epoch=30)
    assert run_id(a, "linprobe") == f"full_ep30_{variant}_{input_mask}"
    assert expected_checkpoint(a, "pretrain") == tmp_path/"checkpoints"/f"full_{variant}_{input_mask}"/"pretrain/checkpoint-30.pth"
    assert epochs(a, "linprobe") == (100, 10)
    a.pretrain_epoch = None
    assert run_id(a, "linprobe") == f"full_{variant}_{input_mask}"
    assert expected_checkpoint(a, "pretrain").name == "checkpoint-200.pth"


def test_epoch30_checkpoint_metadata_must_match_the_requested_arm(tmp_path):
    a = SimpleNamespace(root=tmp_path, budget="full", variant="A0prime_v2", input_mask="own", pretrain_epoch=30)
    config_file = tmp_path/"results/full_A0prime_v2_own/pretrain/config.json"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(json.dumps(dict(variant=a.variant, input_mask=a.input_mask, stage="pretrain",
                                         budget="full", epochs=200, git_commit="training-source", manifests={})))
    path = tmp_path/"checkpoint-30.pth"
    args = SimpleNamespace(tokenizer_variant=a.variant, input_mask=a.input_mask)
    torch.save(dict(epoch=30, args=args), path)
    proof = probe_source(path, a)
    assert proof["epoch"] == 30 and proof["schedule_epochs"] == 200
    assert proof["git_commit"] == "training-source"
    # A filename alone must never allow using the wrong epoch or input masking.
    torch.save(dict(epoch=29, args=args), path)
    with pytest.raises(ValueError, match="Checkpoint epoch"):
        probe_source(path, a)
    args.input_mask = "none"
    torch.save(dict(epoch=30, args=args), path)
    with pytest.raises(ValueError, match="input mask"):
        probe_source(path, a)
