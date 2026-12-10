import gzip
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from . import direct8_prepare as prep


def waveform_measurement(row):
    count = row[4] % 3
    measured = np.full((count, 8), row[4], np.float32)
    available = np.ones_like(measured, dtype=bool)
    available[:1, 0] = False
    measured[:1, 3] = np.inf
    return dict(study_id=row[0], subject_id=row[1], batch=row[3], cache_row=row[4],
                peaks=np.arange(count, dtype=np.int16),
                base=dict(shared=measured, shared_opportunity=available,
                          rel=np.zeros((count, 12), np.float32)))


def read_stream(path):
    with gzip.open(path, "rb") as src:
        rows = []
        while src.peek(1):
            rows.append(pickle.load(src))
    return rows


class Direct8PrepareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = [(str(50 + i), "07", "signals", 0, i, i + 100) for i in range(7)]
        self.identity = dict(manifest_sha256="1" * 64, smoke_records=2, chunksize=3)
        standin = patch.object(prep.data, "do_record", side_effect=waveform_measurement)
        self.measure = standin.start()
        self.addCleanup(standin.stop)

    def test_resumed_ordered_stream_skips_published_chunks(self):
        def interrupted(rows):
            if rows[0][4] == 5:
                raise RuntimeError("interrupted")
            return map(prep.compact_record, rows)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            prep.build_streams(self.out, self.rows, self.identity, interrupted)
        smoke = read_stream(self.out / "smoke.pkl.gz")
        self.assertEqual([r["study_id"] for r in smoke], ["50", "51"])
        self.assertFalse((self.out / "targets.pkl.gz").exists())
        self.assertEqual(self.measure.call_count, 5)

        report = prep.build_streams(self.out, self.rows, self.identity, lambda rows: map(prep.compact_record, rows))
        self.assertEqual(self.measure.call_count, 7)
        all_rows = read_stream(self.out / "targets.pkl.gz")
        self.assertEqual([r["study_id"] for r in all_rows], [r[0] for r in self.rows])
        self.assertEqual(all_rows[0]["base"]["shared"].shape, (0, 8))
        self.assertEqual(set(all_rows[1]["base"]), {"shared", "shared_opportunity"})
        for i, row in enumerate(all_rows):
            self.assertEqual(len(row["peaks"]), i % 3)
            if i % 3:
                self.assertTrue(np.isnan(row["base"]["shared"][0, [0, 3]]).all())
                self.assertEqual(row["base"]["shared"][0, 1], i)
        self.assertEqual(report["targets_sha256"], prep.data.digest(self.out / "targets.pkl.gz"))
        self.assertEqual(report["records"], 7)
        self.assertEqual(report["valid_beats_per_axis"]["rr_interval"], 2)
        self.assertFalse(report["include_rel"])
        def forbid(rows):
            self.fail("Valid published chunks must not re-read the archive")
        self.assertEqual(prep.build_streams(self.out, self.rows, self.identity, forbid), report)
        with self.assertRaisesRegex(ValueError, "different manifest"):
            prep.build_streams(self.out, self.rows, dict(self.identity, manifest_sha256="2"*64), forbid)
        first_chunk = sorted((self.out / "chunks").glob("*/rows.pkl.gz"))[0]
        with first_chunk.open("ab") as stream:
            stream.write(b"corrupted")
        with self.assertRaisesRegex(ValueError, "integrity verification"):
            prep.build_streams(self.out, self.rows, self.identity, forbid)

    def test_manifest_only_accepts_registered_backbone_and_preserves_string_ids(self):
        path = self.out / "backbone.csv"
        pd.DataFrame(self.rows, columns=prep.COLUMNS).to_csv(path, index=False)
        manifest_hash = prep.data.digest(path)
        receipt = dict(hashes={"backbone": manifest_hash}, counts={"backbone": {"records": len(self.rows)}})
        (self.out / "manifests.json").write_text(json.dumps(receipt))
        self.assertEqual(prep.manifest_rows(path, manifest_hash), self.rows)
        with self.assertRaisesRegex(ValueError, "registered backbone"):
            prep.manifest_rows(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
