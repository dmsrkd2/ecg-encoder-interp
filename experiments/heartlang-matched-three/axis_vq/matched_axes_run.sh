#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
data=${HEARTLANG_DATA:-"$PWD/data/heartlang-reproduction"}
run=${MATCHED_RUN:-$data/matched-three-720031-v1}
base=$data/continuous-a0/axes8-direct-full-v1
arm=${1:?axes_a0 or axes_v2}
stage=${2:?teacher or backbone}
budget=${3:?full or smoke}
folder="$run/$arm"
case "$arm" in
    axes_a0) cache="$data/phase2/caches/full/MIMIC-IV_QRS"; target="$base/targets";;
    axes_v2) cache="$data/phase2/caches/full/MIMIC-IV_QRS_A0prime_v2"; target="$run/v2-targets";;
    *) exit 2;;
esac
case "$budget" in
    smoke) folder="$run/$arm-smoke"; settings=(--device cpu --smoke-records 16 --microbatch 2); stream=smoke;;
    full) settings=(--device cuda:0 --microbatch 32 --workers 4 --checkpoint-every 500); stream=targets;;
    *) exit 2;;
esac
case "$stage" in
    teacher) inputs=(--measurements "$target/$stream.pkl.gz");;
    backbone) inputs=(--teacher "$folder/teacher/teacher.pth");;
    *) exit 2;;
esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "${HEARTLANG_PYTHON:-python}" -m axis_vq.matched_axes_train "$stage" --arm "$arm" --run "$run" \
    --output "$folder/$stage" --budget "$budget" --without-rel --cache "$cache" \
    --manifest "$base/backbone.csv" --axes-profile "$base/axes_profile.json" "${inputs[@]}" "${settings[@]}"
