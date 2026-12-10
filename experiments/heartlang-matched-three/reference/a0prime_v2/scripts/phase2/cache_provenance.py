"""Record the exact numerical recipe separately from the producing repository revision."""
from dataclasses import asdict
from pathlib import Path
import subprocess

import yaml

from scripts.phase2.manifests import sha256


def receipt(root, config_file, models, producing_commit=None):
    root = Path(root)
    if producing_commit is None:
        run = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, capture_output=True)
        producing_commit = run.stdout.strip() if run.returncode == 0 else None
    config_file = Path(config_file).resolve()
    common = {name: sha256(root/name) for name in
              ("QRSTokenizer.py", "a0prime_tokenizer.py", "scripts/a0prime/datasets_io.py")}
    producer = dict(git_commit=producing_commit, source_hashes=common,
                    cache_writer_sha256=sha256(root/"scripts/phase2/cache_data.py"),
                    config_file=str(config_file), config_sha256=sha256(config_file),
                    config_yaml=yaml.safe_load(config_file.read_text()))
    out = {}
    for variant, model in models.items():
        prime = variant != "A0"
        recipe = dict(variant=variant, fs=model.fs, token_len=model.token_len,
                      max_len=model.max_len, used_channels=list(model.used_channels), sources=common,
                      effective_settings=asdict(model.config) if prime else {},
                      config_sha256=producer["config_sha256"] if prime else None)
        out[variant] = dict(recipe=recipe, producer=producer)
    return out


def require_same_recipe(summary, expected):
    if summary.get("receipt", {}).get("recipe") != expected["recipe"]:
        raise ValueError("cache recipe is absent or differs from the requested tokenizer settings/source; "
                         "preserve that cache and use a fresh destination")
