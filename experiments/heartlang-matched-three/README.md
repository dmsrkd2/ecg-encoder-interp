# Four-model comparison

[Project overview](../../README.md) | [Metric definitions](../../docs/methods.md) | [Scores](../../docs/results/paper8_comparison.csv)

Two segmentations crossed with two pretraining targets. `A0` is the original HeartLang segmentation and `v2` is the improved one.

| Model | Teacher learns | Backbone predicts for masked beats |
|---|---|---|
| A0 + VQ | Waveform reconstruction with vector quantization | VQ code |
| v2 + VQ | Same, on v2 patches with loss on the beat's own interval | VQ code |
| A0 + 8 axes | Waveform reconstruction and eight clinical measurements per beat | Teacher's eight coordinates |
| v2 + 8 axes | Same, on v2 patches with loss on the beat's own interval | Teacher's eight coordinates |

The axes are RR interval, P, QRS and T axes, P duration, PR segment, QRS duration and JT interval. They are measured on the raw waveform at the detected beats. Both eight-axis models use the same normalization, fitted on the 80,004 A0 teacher records.

All teachers train for 100 epochs on the MIMIC-IV-ECG validation split (80,004 records). All backbones are epoch-30 checkpoints of a 200-epoch schedule on the training split (720,031 records). Linear evaluation uses seed 0.

## Setup

Python 3.9, CUDA PyTorch 2.3 and [requirements.txt](requirements.txt). Keep run outputs outside the repository.

```bash
cd experiments/heartlang-matched-three
export HEARTLANG_DATA=/path/to/heartlang-reproduction
export MIMIC_ECG_ARCHIVE=/path/to/mimic-iv-ecg-1.0.zip
export HEARTLANG_PYTHON="$(command -v python)"
export A0_RUN=/path/to/new-runs/paper8-a0
export V2_RUN=/path/to/new-runs/paper8-v2
export COMPARISON=/path/to/new-runs/seed0-comparison
python reference/verify.py
```

| Input | Used for |
|---|---|
| MIMIC-IV-ECG ZIP and `$HEARTLANG_DATA/phase2/manifests/mimic/full_{val,train}.csv` | Splits and waveform lookup |
| `$HEARTLANG_DATA/phase2/caches/full/{MIMIC-IV_QRS,MIMIC-IV_QRS_A0prime_v2}/` | Tokenized MIMIC-IV-ECG, eight shards each. v2 also needs beat positions and ownership masks |
| `$HEARTLANG_DATA/phase2/caches/`, `phase2/manifests/lp/` | Inputs and fixed splits of the six downstream tasks |
| `results/full_ep30_A0_none/`, `results/full_ep30_A0prime_v2_own/` and their checkpoints from the VQ runs | Evaluation settings and seed-0 predictions of the two VQ models |

Start new training in an empty run directory. Resuming compares the source and input hashes stored in the checkpoint.

## Train the eight-axis models

Initialize both runs. Each `protocol.json` records the tokenizer, split sizes, list hashes and epoch budget.

```bash
python -m axis_vq.paper8_init \
  --data-root "$HEARTLANG_DATA" --a0-run "$A0_RUN" --v2-run "$V2_RUN"
```

Check target generation and the teacher-to-backbone handoff on 16 real records:

```bash
python -m axis_vq.paper8_data --run "$A0_RUN" --data-root "$HEARTLANG_DATA" \
  --archive "$MIMIC_ECG_ARCHIVE" --smoke-only
python -m axis_vq.paper8_v2_data --run "$V2_RUN" --a0-run "$A0_RUN" \
  --data-root "$HEARTLANG_DATA" --archive "$MIMIC_ECG_ARCHIVE" --smoke-only
for run in "$A0_RUN" "$V2_RUN"; do
  for stage in teacher backbone; do
    python -m axis_vq.paper8_train "$stage" --run "$run" --data-root "$HEARTLANG_DATA" \
      --budget smoke --device cpu --workers 0 || exit 1
  done
done
```

Then run the full training, one command per GPU. Each run prepares the targets and trains the teacher (15,600 steps) and the backbone (42,180 steps). Effective batch size is 512, and 50% of the beats are masked.

```bash
# GPU 0
bash axis_vq/paper8_run.sh "$A0_RUN" 0
```

```bash
# GPU 1
bash axis_vq/paper8_run.sh "$V2_RUN" 1
```

## Evaluate

Six tasks with 100%, 10% and 1% of the training labels, 18 conditions per model. Each linear classifier trains for 100 epochs on the frozen backbone, and the checkpoint with the best validation AUROC is tested.

Start these in separate terminals. They wait for the backbones to finish, and the first one builds the four-model table at the end.

```bash
bash axis_vq/paper8_eval_run.sh a0 "$A0_RUN" "$V2_RUN" "$COMPARISON"
```

```bash
bash axis_vq/paper8_eval_run.sh v2 "$A0_RUN" "$V2_RUN" "$COMPARISON"
```

To rebuild the table from finished evaluations:

```bash
for run in "$A0_RUN" "$V2_RUN"; do
  python -m axis_vq.paper8_eval verify --run "$run" --phase2-root "$HEARTLANG_DATA/phase2" || exit 1
done
python -m axis_vq.paper8_eval_compare --a0-run "$A0_RUN" --v2-run "$V2_RUN" \
  --phase2-root "$HEARTLANG_DATA/phase2" --output "$COMPARISON"
```

`comparison.md` and `comparison.csv` contain the macro-AUROC tables. All models are matched on test records and label order.
