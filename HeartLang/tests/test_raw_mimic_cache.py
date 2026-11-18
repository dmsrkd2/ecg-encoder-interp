import csv

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from scripts.a0prime.datasets_io import mimic_split_records


@pytest.mark.parametrize("split", ["train", "val"])
def test_raw_cache_order_matches_upstream_rows_and_prefix(tmp_path, split):
    # Exercise the final, partial upstream batch. File contents are unnecessary
    # for enumerating rows: this also confirms no measurements CSV is required.
    size = 100100 + 22
    with (tmp_path / "record_list.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["study_id", "path"])
        writer.writerows((str(i), f"./record{i}") for i in range(size))
    train, val = train_test_split(np.arange(100100, size), test_size=.1, random_state=0)
    expected = train if split == "train" else val
    for limit in (None, 2):
        rows, records = mimic_split_records(tmp_path, 1, split, limit)
        np.testing.assert_array_equal(rows, expected[:limit])
        assert [spec.record_id for spec in records] == [str(i) for i in expected[:limit]]
        assert all(spec.path == str(tmp_path / ("record" + spec.record_id)) for spec in records)
        assert all(spec.split == split for spec in records)
