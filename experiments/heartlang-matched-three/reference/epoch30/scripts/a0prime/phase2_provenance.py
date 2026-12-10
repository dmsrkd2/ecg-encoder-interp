"""Small, reproducible receipts for phase 2 analysis artifacts."""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity():
    git = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
    config = ROOT/"configs/a0prime.yaml"
    return {"git_commit":git, "tokenizer_config_file":str(config), "tokenizer_config_sha256":sha256(config)}


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()
