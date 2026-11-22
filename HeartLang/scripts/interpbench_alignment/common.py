"""Immutable paths and provenance for Table S1 alignment."""
import hashlib
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[3]
EXISTING = (PROJECT / 'outputs/heartlang-interpbench/results').resolve().parent
SOURCE_PROJECT = EXISTING.parents[1]
OFFICIAL = EXISTING / 'interpbench'
OUT = SOURCE_PROJECT / 'outputs/interpbench-alignment'
ARTIFACTS = PROJECT / 'HeartLang/reports/artifacts/interpbench_alignment'
REPORT = PROJECT / 'HeartLang/reports/interpbench_alignment.md'
PIN = 'de4e19d9ee8786eadef9d6530a01d585f933e8fc'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def identity():
    return {'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=PROJECT, text=True).strip(),
            'source_sha256': {str(path.relative_to(PROJECT)): sha256(path) for path in Path(__file__).parent.glob('*') if path.is_file()}}


def verify_official():
    actual = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=OFFICIAL, text=True).strip()
    if actual != PIN or subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=OFFICIAL).returncode:
        raise RuntimeError('Official checkout differs from the fixed source')
