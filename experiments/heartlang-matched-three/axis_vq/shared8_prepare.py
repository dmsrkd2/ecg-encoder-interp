"""Reuse the verified A0 manifest and fit measurements for the fixed eight-axis arm."""
import argparse
import csv
import gzip
import hashlib
import json
import pickle
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_once(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_json(path, value):
    save_once(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def initialize(old, run):
    protocol = Path(__file__).with_name("shared8_protocol.json")
    save_once(run / "protocol.json", protocol.read_bytes())
    receipt_path = old / "manifests.json"
    receipt = json.loads(receipt_path.read_text())
    for name in ("teacher", "backbone", "fit"):
        csv_name = f"{name}.csv"
        if sha(old / csv_name) != receipt["hashes"][name]:
            raise ValueError(f"Source manifest hash changed: {name}")
        save_once(run / csv_name, (old / csv_name).read_bytes())
    receipt["base_receipt_sha256"] = sha(receipt_path)
    receipt["protocol_sha256"] = sha(protocol)
    save_json(run / "manifests.json", receipt)
    fit = records(run / "fit.csv")
    rows = records(run / "teacher.csv")
    if len(rows) != 80004 or len(fit) != 16000 or rows[:len(fit)] != fit:
        raise ValueError("Teacher manifest does not start with the verified fit records")
    tail = run / "teacher_remaining.csv"
    if not tail.exists():
        tmp = tail.with_suffix(".tmp")
        with tmp.open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=rows[0].keys())
            out.writeheader()
            out.writerows(rows[len(fit):])
        tmp.replace(tail)
    if records(tail) != rows[len(fit):]:
        raise ValueError("Teacher remainder manifest differs from source")


def profile(old, run):
    import numpy as np
    from axis_vq.continuous_gates import SHARED, ANGLES, fit_one, read_split
    p = old / "fit.pkl.gz"
    split = read_split(p, ("base",))
    rows = records(run / "fit.csv")
    if split["studies"] != {r["study_id"] for r in rows} or split["subjects"] != {r["subject_id"] for r in rows}:
        raise ValueError("Measurement and fit manifest ID sets differ")
    shared = {}
    for i, name in enumerate(SHARED):
        values = split["values"]["base"][:, i]
        eligible = split["opp"]["base"][:, i] & np.isfinite(values)
        shared[name] = fit_one(values[eligible], split["sid"][eligible], name in ANGLES)
        if not shared[name]["nondegenerate"]:
            raise ValueError(f"Unusable fit scale for {name}")
    spec = json.loads((run / "protocol.json").read_text())
    if spec["shared_axes"] != list(SHARED):
        raise ValueError("Protocol and target order differ")
    save_json(run / "axes_profile.json", dict(profile=spec["profile"], shared_axes=list(SHARED),
              include_rel=False, protocol_sha256=sha(run / "protocol.json"), scaling={"shared": shared},
              fit_records=len(rows), fit_measurements_sha256=sha(p), fit_manifest_sha256=sha(run / "fit.csv")))


def combine(old, run):
    manifests = [records(run / "fit.csv"), records(run / "teacher_remaining.csv")]
    inputs = [old / "fit.pkl.gz", run / "teacher_remaining.pkl.gz"]
    final = run / "teacher.pkl.gz"
    if final.exists():
        return
    tmp = final.with_suffix(".partial")
    count = 0
    with gzip.open(tmp, "wb", compresslevel=1) as dest:
        for path, manifest in zip(inputs, manifests):
            with gzip.open(path, "rb") as stream:
                for row in manifest:
                    data = pickle.load(stream)
                    for key in ("study_id", "subject_id", "batch", "cache_row"):
                        if str(data[key]) != row[key]:
                            raise ValueError(f"Target manifest misalignment at row {count}, field {key}")
                    data["base"] = {k:data["base"][k] for k in ("shared", "shared_opportunity")}
                    pickle.dump(data, dest, protocol=4)
                    count += 1
                if stream.peek(1):
                    raise ValueError("Target stream has extra records")
    if count != 80004:
        raise ValueError(f"Unexpected target count {count}")
    tmp.replace(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["initialize", "profile", "combine"])
    parser.add_argument("old", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    {"initialize":initialize, "profile":profile, "combine":combine}[args.action](args.old, args.run)
