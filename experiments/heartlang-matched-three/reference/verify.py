"""Verify the bundled HeartLang sources against pinned Git blob IDs.

IDs come from each training checkout, except paths.yaml and experiment.py, where machine-specific
paths were replaced for release and the ID is that of the released file.
"""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REVISIONS = {
    "a0prime_v2": "70a732c573ecbfc8e5f9caca6a02c6ad1738ecd2",
    "epoch30": "004dc900599dd9378863fdb2cb1a05b33ddb522e",
}


def bundled_commit(repo):
    """Return the verified revision for a bundled path, or None for a separate checkout."""
    repo = Path(repo).resolve()
    if repo.parent != ROOT or repo.name not in REVISIONS:
        return None
    expected = json.loads((ROOT / (repo.name + ".json")).read_text())
    for name, blob in expected.items():
        path = repo / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing historical source file: {path}")
        content = path.read_bytes()
        header = f"blob {len(content)}\0".encode("ascii")
        if hashlib.sha1(header + content).hexdigest() != blob:
            raise ValueError(f"Historical source file differs from its pinned Git blob: {path}")
    extra = sorted(str(p.relative_to(repo)) for p in repo.rglob("*.py")
                   if p.relative_to(repo).as_posix() not in expected)
    if extra:
        raise ValueError(f"Unexpected Python files in historical sources: {extra}")
    return REVISIONS[repo.name]


if __name__ == "__main__":
    for name in REVISIONS:
        print(name, bundled_commit(ROOT / name))
