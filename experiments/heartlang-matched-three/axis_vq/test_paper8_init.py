import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .paper8_init import initialize


class PaperSplitProtocolTest(unittest.TestCase):
    def test_both_arms_share_the_schedule_and_validation_scaling(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            data, a0, v2 = root / "data", root / "a0", root / "v2"
            paths = initialize(data, a0, v2)
            original = [path.read_bytes() for path in paths]
            self.assertEqual([p.read_bytes() for p in initialize(data, a0, v2)], original)
            baseline, variant = map(json.loads, original)
            self.assertEqual(baseline["stages"], variant["stages"])
            self.assertEqual(baseline["shared_axes"], variant["shared_axes"])
            self.assertEqual((baseline["input_mask"], variant["input_mask"]), ("none", "own"))
            self.assertEqual(Path(variant["shared_axis_profile_from"]), a0 / "data/axes_profile.json")
            for name, split, count, epochs, schedule in (
                    ("teacher", "val", 80004, 100, 100), ("backbone", "train", 720031, 30, 200)):
                stage = baseline["stages"][name]
                self.assertEqual(Path(stage["official_manifest"]),
                                 data / "phase2/manifests/mimic" / f"full_{split}.csv")
                self.assertEqual((stage["split"], stage["records"], stage["epochs"], stage["lr_schedule_epochs"]),
                                 (split, count, epochs, schedule))

    def test_preexisting_other_protocol_is_preserved(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            a0, v2 = root / "a0", root / "v2"
            v2.mkdir()
            previous = v2 / "protocol.json"
            previous.write_text('{"stages_use_same_records": true}\n')
            with self.assertRaises(ValueError):
                initialize(root / "data", a0, v2)
            self.assertFalse((a0 / "protocol.json").exists())
            self.assertEqual(json.loads(previous.read_text()), {"stages_use_same_records": True})
