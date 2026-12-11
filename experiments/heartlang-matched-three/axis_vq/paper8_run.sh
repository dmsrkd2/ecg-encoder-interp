#!/usr/bin/env bash
set -Eeuo pipefail

run=$(realpath -e "${1:?run directory}")
gpu=${2:?GPU index}
prep_session=${3:-}
data=$(realpath -e "${HEARTLANG_DATA:?prepared data root}")
python=${HEARTLANG_PYTHON:-${PYTHON_BIN:-python}}
cd "$(dirname "$0")/.."
reference=${HEARTLANG_REFERENCE:-reference/a0prime_v2}
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$run/workflow"
exec 9>"$run/workflow/pipeline.lock"
flock -n 9
exec >>"$run/workflow/pipeline.log" 2>&1

status() {
    "$python" - "$run/workflow/status.json" "$1" "$gpu" "${2:-}" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

path, state, gpu, detail = sys.argv[1:]
out = Path(path)
current = dict(state=state, gpu=int(gpu), time=datetime.now().astimezone().isoformat(), detail=detail)
tmp = out.with_suffix(".tmp")
tmp.write_text(json.dumps(current, indent=2) + "\n")
tmp.replace(out)
print(current["time"], state, detail, flush=True)
PY
}

prepare() (
    local dest=$1
    shift
    mkdir -p "$dest/workflow"
    exec 8>"$dest/workflow/data-dispatch.lock"
    flock 8
    if [[ -s "$dest/data/axes_profile.json" && -s "$dest/data/targets/complete.json" ]]; then return; fi
    "$python" -m "$@" --run "$dest" --data-root "$data" --reference-repo "$reference" \
        --archive "${MIMIC_ECG_ARCHIVE:?MIMIC-IV-ECG archive}" >>"$dest/data-prepare.log" 2>&1
    [[ -s "$dest/data/axes_profile.json" && -s "$dest/data/targets/complete.json" ]]
)

phase=initializing
trap 'status failed "$phase (exit $?)"' ERR
phase=data_preparation
status "$phase"
if [[ -n "$prep_session" ]]; then
    while [[ ! -f "$run/data/axes_profile.json" ]] && tmux has-session -t "=$prep_session" 2>/dev/null; do
        sleep 15
    done
fi
arm=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["arm"])' "$run/protocol.json")
case "$arm" in
    axes_a0) prepare "$run" axis_vq.paper8_data --workers 5 ;;
    axes_v2)
        a0=$("$python" -c 'import json,sys,pathlib; print(pathlib.Path(json.load(open(sys.argv[1]))["shared_axis_profile_from"]).parents[1])' "$run/protocol.json")
        prepare "$a0" axis_vq.paper8_data --workers 5
        prepare "$run" axis_vq.paper8_v2_data --workers 4 --a0-run "$a0"
        ;;
    *) status failed "Unknown arm $arm"; exit 2 ;;
esac

for budget in smoke full; do
    for stage in teacher backbone; do
        phase="${budget}_${stage}"
        status "$phase"
        if [[ $budget == smoke ]]; then
            device=cpu
            workers=0
        else
            device=cuda:0
            workers=4
        fi
        "$python" -m axis_vq.paper8_train "$stage" --run "$run" --data-root "$data" \
            --budget "$budget" --device "$device" --workers "$workers" >>"$run/workflow/$phase.log" 2>&1
    done
done
status completed
