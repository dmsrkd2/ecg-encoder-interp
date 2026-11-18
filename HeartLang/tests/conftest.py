from pathlib import Path
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
UPSTREAM = "a08afd8117e813fee212a1ac283db4a7140a4669"


@pytest.fixture(scope="session")
def upstream_tokenizer():
    """Run the unmodified tokenizer from the baseline commit as our oracle."""
    source = subprocess.check_output(["git", "show", f"{UPSTREAM}:QRSTokenizer.py"], cwd=ROOT)
    module = types.ModuleType("heartlang_frozen_a0")
    exec(compile(source, f"{UPSTREAM}:QRSTokenizer.py", "exec"), module.__dict__)
    return module.QRSTokenizer
