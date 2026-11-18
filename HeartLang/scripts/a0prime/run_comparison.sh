#!/usr/bin/env bash
# Run the three configurations after preparing their data caches.
set -euo pipefail
cd "$(dirname "$0")/../.."
budget=screening
smoke=()
root=${HEARTLANG_ARTIFACT_ROOT:-/path/to/workspace/heartlang-reproduction/phase2}
gpus=1
workers=4
while (( $# )); do
  case "$1" in
    --budget) budget=${2:?}; shift 2 ;;
    --artifact-root) root=${2:?}; shift 2 ;;
    --gpus) gpus=${2:?}; shift 2 ;;
    --workers) workers=${2:?}; shift 2 ;;
    --smoke) smoke=(--smoke); shift ;;
    *) echo "Usage: $0 --budget screening|full [--smoke] [--artifact-root DIR] [--gpus N] [--workers N]" >&2; exit 2 ;;
  esac
done
case "$budget" in full|screening) ;; *) exit 2 ;; esac
py=${HEARTLANG_PYTHON:-python}
scope=$budget
physical=full
manifest=intrinsic_train
device=cuda
if [[ $gpus == 0 ]]; then device=cpu; fi
tasks=(cpsc2018 csn ptb_super ptb_sub ptb_form ptb_rhythm)
percentages=(1 10 100)
if (( ${#smoke[@]} )); then
  scope=smoke
  physical=smoke
  manifest=smoke_train
  tasks=(ptb_super)
  percentages=(1)
fi
common=(--budget "$budget" --artifact-root "$root" --gpus "$gpus" --workers "$workers" "${smoke[@]}")
eval_common=(--artifact-root "$root" --budget "$scope" --device "$device")
for variant in A0 A0prime_v2; do
  scripts/a0prime/vqhbr_mimic.sh "${common[@]}" --variant "$variant" --input-mask none
  mask_options=(none)
  if [[ $variant == A0prime_v2 ]]; then mask_options+=(own); fi
  for mask in "${mask_options[@]}"; do
    scripts/a0prime/pretrain_mimic.sh "${common[@]}" --variant "$variant" --input-mask "$mask"
    scripts/a0prime/linprobe_all.sh "${common[@]}" --variant "$variant" --input-mask "$mask"
  done
done
vq_epochs=100
if [[ $budget == screening ]]; then vq_epochs=20; fi
if [[ $scope == smoke ]]; then vq_epochs=1; fi
vq_ckpt() { echo "$root/checkpoints/${scope}_${1}_none/vqhbr/checkpoint-${vq_epochs}.pth"; }
for variant in A0 A0prime_v2; do
  shared=()
  if [[ $variant == A0prime_v2 ]]; then shared=(--also-input-mask own); fi
  for task in "${tasks[@]}"; do
    "$py" scripts/a0prime/code_probe.py "${eval_common[@]}" --variant "$variant" --input-mask none \
      --task "$task" --checkpoint "$(vq_ckpt "$variant")" --percentages "${percentages[@]}" \
      --seeds 0 1 2 "${shared[@]}"
  done
done
"$py" scripts/a0prime/intrinsic.py "${eval_common[@]}" \
  --manifest "$root/manifests/mimic/${manifest}.csv" --val-manifest "$root/manifests/mimic/${scope}_val.csv" \
  --a0-checkpoint "$(vq_ckpt A0)" --v2-checkpoint "$(vq_ckpt A0prime_v2)" \
  --a0-cache "$root/caches/$physical/MIMIC-IV_QRS" --v2-cache "$root/caches/$physical/MIMIC-IV_QRS_A0prime_v2"
"$py" scripts/a0prime/aggregate.py --results-root "$root/results" --budget "$scope" \
  --output "$root/results/$scope/a0prime_results.md"
