"""Exercise split-path resolution and row/label alignment when one record fails."""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_prepare_split_with_raw_quality_sidecars(tmp_path):
    paths = tmp_path / "paths.yaml"
    paths.write_text("prepared_root: input\ncache_root: output\n")
    source = tmp_path / "input/CPSC2018/data"
    source.mkdir(parents=True)
    source_data = np.random.RandomState(0).normal(size=(3, 12, 400))
    np.save(source / "val_data.npy", source_data)
    np.save(source / "val_labels.npy", np.array([[1, 0], [0, 1], [1, 1]]))
    invalid = np.zeros((3, 12))
    invalid[1, 0] = 9.0  # A malformed quality sidecar should only skip this row.
    np.save(source / "val_invalid_fractions.npy", invalid)
    rails = np.zeros_like(invalid)
    rails[2, 1:3] = 1.0
    np.save(source / "val_saturation_fractions.npy", rails)
    subprocess.run([sys.executable, str(ROOT / "QRSTokenizer.py"), "--dataset_name", "CPSC2018",
                    "--variant", "A0prime", "--paths", str(paths), "--workers", "2",
                    "--stage", "val", "--no-plot"], cwd=ROOT, check=True)
    out = tmp_path / "output/CPSC2018_QRS_A0prime/data"
    np.testing.assert_array_equal(np.load(out / "val_record_indices.npy"), [0, 2])
    np.testing.assert_array_equal(np.load(out / "val_labels.npy"), [[1, 0], [1, 1]])
    assert np.load(out / "val_data.npy").shape == (2, 256, 96)
    assert json.loads((out / "val_failures.jsonl").read_text())["input_index"] == 1
    with gzip.open(out / "val_metadata.jsonl.gz", "rt") as stream:
        assert [json.loads(line)["used_lead_count"] for line in stream] == [12, 10]
