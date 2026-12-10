import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from . import direct8_full_manifest as mod
from .direct8_prepare import manifest_rows


class FullManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.tmp.name)
        parent = root / "prior"
        parent.mkdir()
        self.out = root / "new"
        self.out.mkdir()
        self.src = root / "original.csv"
        source = pd.DataFrame(dict(record_id=["005", "002", "004", "001"],
                                   manifest_index=[4, 1, 3, 0], batch=[0, 0, 1, 1],
                                   source_row=[0, 1, 0, 1], cache_row=[0, 1, 0, 1]))
        source.to_csv(self.src, index=False)
        self.index = pd.DataFrame(dict(study_id=["001", "002", "003", "004", "005"],
                                       subject_id=["p2", "p1", "p3", "p1", "p1"],
                                       path=["a", "b", "c", "d", "e"]))
        fit = pd.DataFrame([["002", "p1", "b", 0, 1, 1], ["005", "p1", "e", 0, 0, 4]], columns=mod.COLUMNS)
        fit.to_csv(parent / "fit.csv", index=False)
        self.protocol = dict(objective="direct_measured_shared8", shared_axes=list(mod.SHARED_AXES),
                             include_rel=False)
        (parent / "protocol.json").write_text(json.dumps(self.protocol))
        full_protocol = root / "new_protocol.json"
        full_protocol.write_text(json.dumps(dict(**self.protocol, full=True)))
        data = dict(profile="A0", seed=0, objective=self.protocol["objective"],
                    counts={"fit":{"records":2}}, hashes={"fit":mod.sha(parent / "fit.csv")},
                    protocol_sha256=mod.sha(parent / "protocol.json"))
        (parent / "manifests.json").write_text(json.dumps(data))
        self.scaling = {"shared": {name: {"center": 150., "scale": 25.} for name in mod.SHARED_AXES}}
        profile = dict(**self.protocol, fit_records=2, fit_manifest_sha256=data["hashes"]["fit"],
                       protocol_sha256=data["protocol_sha256"], scaling=self.scaling)
        (parent / "axes_profile.json").write_text(json.dumps(profile))
        for key, value in dict(TRAIN_RECORDS=4, FIT_RECORDS=2, TRAIN_SHA=mod.sha(self.src),
                               FIT_SHA=mod.sha(parent / "fit.csv"), FULL_PROTOCOL=full_protocol).items():
            self.stack.enter_context(patch.object(mod, key, value))
        self.stack.enter_context(patch.object(mod, "upstream", return_value=object()))
        self.stack.enter_context(patch.object(mod, "waveform_index", return_value=self.index))
        self.args = Namespace(full_train=self.src, parent=parent, out=self.out,
                              reference_repo=root / "ref", archive=root / "mimic.zip")

    def test_provenance_fit_overlap_and_exact_source_order_on_repeat(self):
        receipt = mod.initialize(self.args)
        rows = manifest_rows(self.out / "backbone.csv", receipt["hashes"]["backbone"])
        self.assertEqual([(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows],
                         [("005","p1","e",0,0,4), ("002","p1","b",0,1,1),
                          ("004","p1","d",1,0,3), ("001","p2","a",1,1,0)])
        self.assertEqual(receipt["ordered_study_ids_sha256"],
                         mod.hashlib.sha256(b"005\n002\n004\n001\n").hexdigest())
        self.assertEqual(receipt["counts"]["backbone"], {"records":4,"patients":2})
        self.assertEqual(receipt["fit_overlap_records"], 2)
        self.assertEqual(receipt["fit_overlap_patients"], 1)
        self.assertEqual((self.out / "full_train.csv").read_bytes(), self.src.read_bytes())
        self.assertEqual((self.out / "fit.csv").read_bytes(), (self.args.parent / "fit.csv").read_bytes())
        self.assertEqual(json.loads((self.out / "axes_profile.json").read_text())["scaling"], self.scaling)
        self.assertEqual(receipt, mod.initialize(self.args))
        (self.out / "backbone.csv").write_text("existing output with other records")
        with self.assertRaisesRegex(ValueError, "immutable manifest"):
            mod.initialize(self.args)

    def test_unexpected_source_and_wrong_archive_mapping_refused(self):
        self.index.loc[4, "study_id"] = "999"
        with self.assertRaisesRegex(ValueError, "Archive IDs"):
            mod.initialize(self.args)
        self.src.write_bytes(self.src.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "original HeartLang train SHA"):
            mod.initialize(self.args)

    def test_duplicate_ids_or_changed_cache_position_refused(self):
        original = pd.read_csv(self.src, dtype=mod.SOURCE_DTYPES)
        for col, val in (("record_id", "004"), ("manifest_index", 3), ("cache_row", 1)):
            with self.subTest(col=col):
                damaged = original.copy()
                damaged.loc[0, col] = val
                with self.assertRaisesRegex(ValueError, "cache rows"):
                    mod.enrich(damaged, self.index)


if __name__ == "__main__":
    unittest.main()
