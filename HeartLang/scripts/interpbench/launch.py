"""Detach a logged benchmark command from SSH and tool sessions."""
import argparse
import os
from pathlib import Path
import signal
import sys
import time

from common import DEFAULT_ROOT, PROJECT, write_json


def main(root, name, command):
    receipt = root / f"{name}_pid.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    first = os.fork()
    if first:
        os.waitpid(first, 0)
        for _ in range(100):
            if receipt.exists():
                print(f"SSH와 독립된 백그라운드 작업 시작: {receipt}", flush=True)
                return
            time.sleep(.05)
        raise TimeoutError("The independent process did not start")
    os.setsid()
    if os.fork():
        os._exit(0)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    os.chdir(PROJECT)
    os.environ.update({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2",
                       "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONUNBUFFERED": "1"})
    with open(os.devnull, "rb") as incoming, (root / f"{name}.log").open("ab", buffering=0) as outgoing:
        os.dup2(incoming.fileno(), 0)
        os.dup2(outgoing.fileno(), 1)
        os.dup2(outgoing.fileno(), 2)
    write_json(receipt, {"pid": os.getpid(), "parent": os.getppid(), "session": os.getsid(0), "command": command})
    os.execv(command[0], command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--name", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not Path(command[0]).is_absolute():
        parser.error("An absolute executable path is required")
    main(args.root.resolve(), args.name, command)
