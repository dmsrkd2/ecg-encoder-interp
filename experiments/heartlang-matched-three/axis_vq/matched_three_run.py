"""Run the matched 720031-record comparison on available, separate GPUs."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("HEARTLANG_DATA", ROOT / "data" / "heartlang-reproduction")).resolve()
RUN = Path(os.environ.get("MATCHED_RUN", DATA / "matched-three-720031-v1")).resolve()
ARMS = ("vq_v2", "axes_a0", "axes_v2")


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record(path, **values):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(time=stamp(), **values), indent=2) + "\n")
    tmp.replace(path)


def training_command(arm, stage):
    if arm == "vq_v2":
        return [sys.executable, "-m", "axis_vq.matched_v2", "--run", str(RUN), "--stage", stage]
    return ["bash", "axis_vq/matched_axes_run.sh", arm, stage, "full"]


def training_path(arm, stage):
    return RUN / ("standalone-v2" if arm == "vq_v2" else arm) / stage / "complete.json"


def all_jobs():
    # Run one matched 100% panel per arm before the secondary label fractions.
    jobs = []
    for arm in ARMS:
        smoke = "standalone-v2-smoke" if arm == "vq_v2" else arm + "-smoke"
        required = [RUN / smoke / stage / "complete.json" for stage in ("teacher", "backbone")]
        if arm == "axes_v2":
            required.append(RUN / "v2-targets/complete.json")
        for stage in ("teacher", "backbone"):
            tag = f"{arm}-{stage}"
            jobs.append((tag, required, training_command(arm, stage), training_path(arm, stage)))
            required = [training_path(arm, stage)]
    for pct in (100, 10, 1):
        for arm in ARMS:
            job = f"{arm}-lp-{pct}"
            command = [sys.executable, "-m", "axis_vq.matched_three_eval", "probe",
                       "--arm", arm, "--run-root", str(RUN), "--percentages", str(pct)]
            jobs.append((job, [training_path(arm, "backbone")], command, None))
        if pct == 100:
            deps = [RUN / "workflow" / (arm + "-lp-100.done") for arm in ARMS]
            jobs.append(("score-100", deps, [sys.executable, "-m", "axis_vq.matched_three_eval_compare",
                                             "--percentages", "100"], RUN / "eval/comparison_100.md"))
    deps = [RUN / "workflow" / f"{arm}-lp-{pct}.done" for arm in ARMS for pct in (100, 10, 1)]
    jobs.append(("score-all", deps, [sys.executable, "-m", "axis_vq.matched_three_eval_compare"],
                 RUN / "eval/comparison.md"))
    return jobs


def available(gpu):
    # A previously started experiment keeps its GPU until its existing controller exits.
    if gpu == 1 and subprocess.run(["tmux", "has-session", "-t", "=prime8_v2_train"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
        return False
    stats = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used",
                                     "--format=csv,noheader,nounits"], text=True)
    return int(stats.strip()) < 400


def worker(gpu):
    state = RUN / "workflow"
    state.mkdir(exist_ok=True)
    with (state / f"worker-{gpu}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_worker(gpu, state)


def run_worker(gpu, state):
    env = dict(os.environ, HEARTLANG_PYTHON=sys.executable, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    jobs = all_jobs()
    while True:
        if (state / "score-all.done").exists():
            return
        if not available(gpu):
            time.sleep(45)
            continue
        ran = False
        for name, deps, command, artifact in jobs:
            done = state / f"{name}.done"
            if done.exists() or not all(p.exists() for p in deps):
                continue
            with (state / f"{name}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done.exists():
                    continue
                failure = state / f"{name}.failure.json"
                previous = json.loads(failure.read_text()) if failure.exists() else {"attempts": 0}
                if previous["attempts"] >= 2 or time.time() < previous.get("retry_after", 0):
                    continue
                log = state / f"{name}.log"
                print(stamp(), f"gpu={gpu}", name, flush=True)
                with log.open("a") as output:
                    output.write(f"\n{stamp()} GPU {gpu} starting {name}\n")
                    output.flush()
                    result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                if result.returncode == 0 and (artifact is None or artifact.is_file()):
                    record(done, gpu=gpu, artifact=str(artifact) if artifact else None)
                else:
                    record(failure, gpu=gpu, returncode=result.returncode, attempts=previous["attempts"] + 1,
                           retry_after=time.time() + 180, log=str(log))
                ran = True
                break
        if not ran:
            time.sleep(30)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, choices=[0, 1], required=True)
    worker(cli.parse_args().gpu)
