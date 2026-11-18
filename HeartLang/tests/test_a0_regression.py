"""Compare complete saved A0 NPY files against the immutable pre-change code."""
import os
from pathlib import Path

import numpy as np
import pytest

from QRSTokenizer import QRSTokenizer
from scripts.a0prime.datasets_io import iter_records, load_record, read_paths

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("dataset", ["CPSC2018", "CSN", "PTB-XL", "MIMIC-IV-ECG"])
def test_real_records_bitwise(dataset, tmp_path, upstream_tokenizer):
    paths = read_paths(Path(os.environ.get("HEARTLANG_PATHS", ROOT / "configs/paths.yaml")))
    try:
        specs = list(iter_records(dataset, paths, limit=20, seed=0))
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    if not specs:
        pytest.skip(f"{dataset}: no input records")
    assert len(specs) == 20
    records = np.stack([load_record(s).data for s in specs])
    old_dir, new_dir = tmp_path / "upstream", tmp_path / "explicit"
    old_dir.mkdir()
    upstream_tokenizer(100, 256, 96, str(old_dir), "test", list(range(12)))(records, plot=False)
    QRSTokenizer(100, 256, 96, new_dir, "test", list(range(12)),
                 variant="A0")(records, plot=False)
    for suffix in ["data", "data_in_chans", "data_in_times"]:
        name = f"test_{suffix}.npy"
        assert (new_dir / name).read_bytes() == (old_dir / name).read_bytes(), name
