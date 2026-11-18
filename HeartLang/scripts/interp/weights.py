"""Extract and audit the user-supplied HeartLang checkpoint bundle."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import zipfile


PROJECT = Path(__file__).resolve().parents[3]
HEARTLANG = PROJECT / "HeartLang"
ROLES = {
    "A0/backbone_epoch30.pth": "A0_backbone",
    "A0/vq_hbr_epoch100.pth": "A0_VQ",
    "A0prime_v2_own/backbone_epoch30.pth": "v2_own_backbone",
    "A0prime_v2_own/vq_hbr_epoch100.pth": "v2_shared_VQ",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def identity():
    return {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
        "script_sha256": sha256(__file__),
    }


def extract(archive, root):
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "weights"
    if destination.exists():
        raise FileExistsError(f"Preserving existing weights directory: {destination}")
    before = archive.stat()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        names = [member.filename for member in members if not member.is_dir()]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        if set(ROLES) - set(names):
            raise ValueError(f"Missing required checkpoint files: {sorted(set(ROLES) - set(names))}")
        for member in members:
            path = PurePosixPath(member.filename)
            mode = member.external_attr >> 16
            if path.is_absolute() or ".." in path.parts or "\\" in member.filename or stat.S_ISLNK(mode):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        required = sum(member.file_size for member in members)
        if shutil.disk_usage(root).free - required < 15 * 1024**3:
            raise RuntimeError("Extraction would leave less than 15 GiB free")
        expected = {}
        if "SHA256SUMS.txt" in names:
            for line in bundle.read("SHA256SUMS.txt").decode().splitlines():
                if line.strip():
                    digest, name = line.split(maxsplit=1)
                    expected[name.lstrip(" *")] = digest
        destination.mkdir()
        rows = []
        for member in members:
            target = destination / member.filename
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            digest = sha256(target)
            match = expected.get(member.filename)
            if match is not None and digest != match:
                raise ValueError(f"Archive checksum differs: {member.filename}")
            rows.append({"path": member.filename, "bytes": member.file_size, "sha256": digest,
                         "role": ROLES.get(member.filename, "documentation"),
                         "identity_evidence": "archive path and README.txt",
                         "bundled_checksum_match": "yes" if match == digest else "not_supplied"})
    after = archive.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError("Archive changed during extraction")
    with (destination / "inventory.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "stage0" / "extraction.json", {
        **identity(), "archive": str(archive), "archive_sha256": sha256(archive),
        "archive_bytes": before.st_size, "uncompressed_bytes": required,
        "files": rows, "executed_archive_scripts": False,
        "bundled_execution_receipts": [name for name in names if PurePosixPath(name).name in {"config.json", "complete.json"}],
    })
    print(f"압축 해제와 체크섬 검증 완료: {len(rows)}개 파일, 체크포인트 {len(ROLES)}개", flush=True)


def load_checkpoint(path):
    import numpy as np
    import torch

    allowed = [argparse.Namespace, (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
               (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               np.dtype, np.ndarray, *[type(np.dtype(name)) for name in
                                     ("float16", "float32", "float64", "int32", "int64", "uint32", "uint64")]]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


def inspect(root):
    import torch

    collected = []
    for relative, role in ROLES.items():
        path = root / "weights" / relative
        checkpoint = load_checkpoint(path)
        settings = checkpoint.get("args", {})
        settings = vars(settings) if isinstance(settings, argparse.Namespace) else settings
        metadata = {key: value for key, value in settings.items()
                    if value is None or isinstance(value, (bool, str, int, float, list, tuple, dict))}
        state = checkpoint.get("model", checkpoint.get("state_dict"))
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint has no model state: {relative}")
        item = {"role": role, "path": str(path), "sha256": sha256(path),
                "epoch": checkpoint.get("epoch"), "checkpoint_keys": list(checkpoint),
                "model_keys": len(state), "args": metadata}
        collected.append(item)
        del checkpoint, state
        print(f"메타데이터 확인: {role}, epoch={item['epoch']}, model tensors={item['model_keys']}", flush=True)
    write_json(root / "stage0" / "checkpoint_metadata.json", {
        **identity(), "torch_version": torch.__version__, "checkpoints": collected,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "inspect"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "extract":
        if args.zip is None:
            parser.error("extract requires --zip")
        extract(args.zip.resolve(), root)
    else:
        inspect(root)


if __name__ == "__main__":
    main()
