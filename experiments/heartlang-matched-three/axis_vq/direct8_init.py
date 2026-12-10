"""Bind the existing A0 backbone split and fit-only scalers to direct supervision."""
import argparse
import json
from pathlib import Path
from axis_vq.shared8_prepare import records, save_json, save_once, sha


def initialize(parent, run):
    run.mkdir(parents=True, exist_ok=True)
    spec = Path(__file__).with_name("direct8_protocol.json")
    save_once(run / "protocol.json", spec.read_bytes())
    protocol = json.loads(spec.read_text())
    source = parent / "manifests.json"
    manifests = json.loads(source.read_text())
    fit_profile_path = parent / "axes_profile.json"
    profile = json.loads(fit_profile_path.read_text())
    if (protocol["objective"] != "direct_measured_shared8"
            or profile["shared_axes"] != protocol["shared_axes"] or profile["include_rel"] is not False
            or profile["fit_manifest_sha256"] != manifests["hashes"]["fit"]
            or manifests["profile"] != "A0" or manifests["seed"] != 0
            or profile["protocol_sha256"] != sha(parent / "protocol.json")
            or profile["protocol_sha256"] != manifests["protocol_sha256"]):
        raise ValueError("Unexpected A0 scaling or source protocol")
    for split, count in (("fit", 16000), ("backbone", 124998)):
        csv = parent / f"{split}.csv"
        if sha(csv) != manifests["hashes"][split] or manifests["counts"][split]["records"] != count:
            raise ValueError(f"Unexpected source manifest: {split}")
        save_once(run / csv.name, csv.read_bytes())
    fit = records(run / "fit.csv")
    backbone = records(run / "backbone.csv")
    if {r["subject_id"] for r in fit} & {r["subject_id"] for r in backbone}:
        raise ValueError("Scalers and backbone manifests overlap in subjects")
    receipt = dict(manifests)
    for key in ("counts", "hashes"):
        receipt[key] = {s: manifests[key][s] for s in ("fit", "backbone")}
    receipt.update(objective=protocol["objective"], protocol_sha256=sha(spec), base_receipt_sha256=sha(source))
    save_json(run / "manifests.json", receipt)
    profile.update(protocol_sha256=sha(spec), objective=protocol["objective"],
                   source_fit_profile_sha256=sha(fit_profile_path))
    save_json(run / "axes_profile.json", profile)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    initialize(args.parent, args.run)
