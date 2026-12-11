"""Bind both original-split eight-axis protocols to the local data and run directories."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from reference.verify import ROOT, bundled_commit


REFERENCE = ROOT / "a0prime_v2"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def preparation_reference(path):
    path = path.resolve(strict=True)
    bundled_commit(REFERENCE)
    if path != REFERENCE:
        for name in ("QRSTokenizer.py", "a0prime_tokenizer.py", "scripts/a0prime/datasets_io.py"):
            if (path / name).read_bytes() != (REFERENCE / name).read_bytes():
                raise ValueError(f"Raw-waveform preparation requires the pinned reference source {name}")
    return path


def make_protocol(arm, data_root, a0_run):
    spec = json.loads((CONFIGS / f"paper8_{arm}_protocol.json").read_text())
    for stage in spec["stages"].values():
        stage["official_manifest"] = str(data_root / stage["official_manifest"])
    spec["parent_comparison"] = str(data_root / spec["parent_comparison"])
    if arm == "v2":
        spec["shared_axis_profile_from"] = str(a0_run / spec["shared_axis_profile_from"])
    return (json.dumps(spec, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def initialize(data_root, a0_run, v2_run):
    a0_run, v2_run = a0_run.resolve(), v2_run.resolve()
    data_root = data_root.resolve()
    if a0_run == v2_run:
        raise ValueError("Each arm needs its own run directory")
    outputs = {a0_run / "protocol.json": make_protocol("a0", data_root, a0_run),
               v2_run / "protocol.json": make_protocol("v2", data_root, a0_run)}
    for path, content in outputs.items():
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"Existing protocol belongs to a different run: {path}")
    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file():
            continue
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            pending = Path(handle.name)
            try:
                handle.write(content)
                handle.flush()
                os.link(pending, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f"Conflicting protocol appeared at {path}")
            finally:
                pending.unlink()
    return tuple(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data-root", "a0-run", "v2-run"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    for path in initialize(args.data_root, args.a0_run, args.v2_run):
        print(path)


if __name__ == "__main__":
    main()
