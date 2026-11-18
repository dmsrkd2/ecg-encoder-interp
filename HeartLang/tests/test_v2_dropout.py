import numpy as np

from a0prime_tokenizer import A0PrimeV2Config, v2_detection_from_energy
from QRSTokenizer import QRSTokenizer
from scripts.a0prime.cache import cache_directory


def test_spatial_recovery_after_transient():
    t = np.arange(1000)
    truth = np.arange(45, 970, 81)
    # A brief large transient feeds an outsized peak to the squared-energy
    # XQRS front end. The remaining complexes and timing stay unchanged.
    raw = sum(np.exp(-.5*((t-r)/1.45)**2) for r in truth)
    raw += 3 * np.exp(-.5*((t-48)/2)**2)
    ecg = np.linspace(.4,1.4,12)[:, None] * raw
    model = lambda v: QRSTokenizer(100,256,96,"","train",list(range(12)),variant=v)
    old = model("A0prime").tokenize_record(ecg)
    new = model("A0prime_v2").tokenize_record(ecg)
    assert len(old["qrs_indices"]) < 3
    assert len(new["qrs_indices"]) == len(truth)
    assert max(abs(new["qrs_indices"] - truth)) <= 15
    assert new["data"].shape == old["data"].shape == (256,96)


def test_primary_peaks_in_well_covered_record_are_identical():
    peaks = np.arange(56, 980, 85)
    # Anchors below the gap trigger must be kept exactly, even at zero energy.
    got = v2_detection_from_energy(np.ones(1000),100,A0PrimeV2Config(),peaks)
    np.testing.assert_array_equal(got,peaks)


def test_v2_configuration_and_cache_are_isolated(tmp_path):
    config = {"eps":2e-6, "v2":{"recovery_gap_s":2.8}}
    old = QRSTokenizer(100,256,96,tmp_path,"test",[0],variant="A0prime",config=config)
    new = QRSTokenizer(100,256,96,tmp_path,"test",[0],variant="A0prime_v2",config=config)
    assert old.config.eps == new.config.eps == 2e-6
    assert not hasattr(old.config,"recovery_gap_s")
    assert new.config.recovery_gap_s == 2.8
    assert cache_directory(tmp_path, "A0prime_v2") != cache_directory(tmp_path, "A0prime")
    assert cache_directory(tmp_path / "MIMIC-IV_QRS_A0prime_v2/batch_0", "A0prime_v2") == (
        tmp_path / "MIMIC-IV_QRS_A0prime_v2/batch_0")
    ecg = np.zeros((1,1,1000))
    old(ecg)
    new(ecg)
    assert (tmp_path / "A0prime/test_metadata.jsonl.gz").is_file()
    assert (tmp_path / "A0prime_v2/test_metadata.jsonl.gz").is_file()
