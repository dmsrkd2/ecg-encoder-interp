#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
arm=${1:?a0 or v2}
a0=$(realpath -e "${2:?A0 eight-axis run}")
v2=$(realpath -e "${3:?v2 eight-axis run}")
output=${4:?comparison output directory}
case "$arm" in
    a0) run="$a0" ;;
    v2) run="$v2" ;;
    *) exit 2 ;;
esac
mkdir -p "$output"
output=$(realpath -e "$output")
state="$output/$arm.status.json"
exec 9>"$output/$arm.lock"
flock -n 9
exec >>"$output/$arm.log" 2>&1
data=${HEARTLANG_DATA:-"$PWD/data/heartlang-reproduction"}
phase2=${HEARTLANG_PHASE2:-"$data/phase2"}
python=${HEARTLANG_PYTHON:-python}
gpu=${HEARTLANG_GPU:-$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu"])' "$run/workflow/status.json")}
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

status() {
    "$python" - "$state" "$1" "$gpu" "${2:-}" <<'PY'
from datetime import datetime
import json
from pathlib import Path
import sys

path, phase, gpu, detail = sys.argv[1:]
value = dict(state=phase, time=datetime.now().astimezone().isoformat(), gpu=int(gpu),
             classifier_seed=0, expected_probes_per_model=18, detail=detail)
target = Path(path)
tmp = target.with_suffix(".tmp")
tmp.write_text(json.dumps(value, indent=2) + "\n")
tmp.replace(target)
print(value["time"], phase, detail, flush=True)
PY
}

phase=audit
trap 'status failed "$phase (exit $?)"' ERR
status "$phase"
"$python" -m axis_vq.paper8_eval audit --run "$run" --phase2-root "$phase2"
phase=waiting_for_backbone
status "$phase" "$run/backbone/paper8_complete.json"
while [[ ! -s "$run/backbone/paper8_complete.json" ]]; do sleep 30; done

phase=linear_evaluation
status "$phase"
probe=("$python" -m axis_vq.paper8_eval probe --run "$run" --phase2-root "$phase2" --workers 4)
if ! "${probe[@]}"; then
    # A previous Phase 2 probe hit a transient process-group port failure.
    # The runner verifies completed cells and resumes the outstanding work.
    status retrying_evaluation
    sleep 30
    "${probe[@]}"
fi
[[ -s "$run/eval/complete.json" ]]
status evaluation_completed "$run/eval/complete.json"

if [[ $arm == a0 ]]; then
    state="$output/comparison.status.json"
    phase=waiting_for_evaluations
    status "$phase"
    while [[ ! -s "$v2/eval/complete.json" ]]; do sleep 30; done
    phase=four_model_comparison
    status "$phase"
    "$python" -m axis_vq.paper8_eval_compare --a0-run "$a0" --v2-run "$v2" \
        --phase2-root "$phase2" --output "$output"
    [[ -s "$output/comparison.csv" && -s "$output/comparison.md" ]]
    status completed "$output/comparison.csv"
fi
