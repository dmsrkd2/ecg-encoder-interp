from types import SimpleNamespace
import importlib.util
from pathlib import Path

import numpy as np

from scripts.a0prime import evaluate_ludb
from scripts.a0prime.evaluate_ludb import reference, score


def test_ludb_waveforms_match_mimic_recipe_byte_for_byte(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "datasets/dataset_preprocess/MIMIC-IV/mimic_preprocess.py"
    spec = importlib.util.spec_from_file_location("upstream_mimic_preprocess", path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    names = [s.lower() for s in upstream.mimic_leads]
    raw = np.random.default_rng(0).normal(size=(5000, 12))
    raw[1:4, 5] = np.nan
    monkeypatch.setattr(evaluate_ludb.wfdb, "rdsamp", lambda path: (
        raw.copy(), {"fs": 500, "sig_name": names, "units": ["mV"]*12}))
    batch = upstream.replace_nan_with_window_average(raw.T[None].copy())
    expected = upstream.bandpass_filter(upstream.reorder_leads(
        upstream.resample_signals(batch, 500, 100), names, evaluate_ludb.LEADS), .67, 40, 100)[0]
    actual, invalid, _ = evaluate_ludb.prepare("synthetic")
    assert invalid[evaluate_ludb.LEADS.index(names[5])] == 3 / 5000
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()


def test_fuse_only_observed_boundaries_and_anchor_to_lead_ii():
    ii = SimpleNamespace(sample=[30, 40, 50, 91, 100, 110, 200, 208, 270],
                         symbol=["(", "p", ")", "(", "N", ")", "N", ")", "t"])
    v2 = SimpleNamespace(sample=[85, 105, 116, 188, 205, 218, 350, 355, 363],
                         symbol=["(", "N", ")", "(", "N", ")", "(", "N", ")"])
    ref, bounds, span, extra, total = reference({"ii":ii, "v2":v2})
    np.testing.assert_array_equal(ref, [100, 200])
    np.testing.assert_array_equal(bounds, [[85, 116], [188, 218]])
    assert span == (30, 270) and extra == 1 and total == 5


def test_annotation_ms_uses_500hz_precision_and_inclusive_tolerance():
    ref = np.array([101, 301, 501])
    bounds = np.array([[95, 112], [290, 322], [477, 540]])
    result = score(ref, bounds, np.array([125, 325, 575]), 50)
    assert (result["tp"],result["fp"],result["fn"]) == (2,1,1)
    assert result["offset_ms"] == [48, 48]
    assert result["inside_matched"] == 0 and result["inside_any"] == 0
    assert score(ref, bounds, np.array([125,325,575]), 150)["tp"] == 3
    assert score(ref, bounds, np.array([], dtype=int), 50)["offset_std_ms"] is None
