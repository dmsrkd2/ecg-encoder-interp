# Reproduction

What can be checked from this repository alone, and what needs data.

| Level | Needs |
|---|---|
| Check the README numbers and redraw the figures | Python 3.10+ and matplotlib |
| Recompute the aggregates | Outputs of earlier runs (summaries, predictions, bootstrap arrays) |
| Train from raw ECG | Datasets, CUDA GPU and the environments below |

## Check the published numbers

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_readme.py --check
python scripts/render_demo.py
```

The check compares the README and the result tables in `docs/results/` with the source aggregates and their SHA-256 hashes. `--write` updates the generated README sections from the same inputs.

If you have local run outputs, pass them in. Anything left out is read from the published aggregates.

```bash
python scripts/reproduce_readme.py --check \
  --phase1b-root "$PHASE1B" --diagnostic-json "$DIAGNOSTIC_JSON" \
  --clinical-summary "$CLINICAL_SUMMARY"
```

- `PHASE1B`: folder with `mimic/summary.json` and `csn/summary.json`
- `DIAGNOSTIC_JSON`: epoch-30 aggregate over three classifier seeds
- `CLINICAL_SUMMARY`: folder with `model_auc.csv` and `model_contrasts.csv`

## Environments

The three parts were developed separately, and there is no single environment for all of them.

| Part | Entry point | Environment |
|---|---|---|
| Segmentation and VQ models | `HeartLang/scripts/a0prime/experiment.py` | [HeartLang/requirements.txt](../HeartLang/requirements.txt), CUDA PyTorch |
| Clinical accessibility | [HeartLang/scripts/interpbench](../HeartLang/scripts/interpbench/README.md) | Python 3.11, CUDA 12.8, pinned ECG-InterpBench |
| Eight-axis models and comparison | [experiments/heartlang-matched-three](../experiments/heartlang-matched-three/README.md) | Python 3.9, PyTorch 2.3 |

## Beat detection

Set the absolute paths in [paths.yaml](../HeartLang/configs/paths.yaml), point `PATHS` to that file and `WORK` to an output folder, then run from the repository root. Skip the first Python command if the CSN arrays already exist.

```bash
export PHASE1B="$WORK/phase1b"
(
  cd HeartLang || exit 1
  set -e
  python -m scripts.a0prime.prepare_downstream_npy --paths "$PATHS" --datasets CSN
  python -m scripts.a0prime.compare_preprocessing --paths "$PATHS" \
    --datasets MIMIC-IV-ECG --output-dir "$WORK/phase1"
  python -m scripts.a0prime.compare_preprocessing --phase1b --paths "$PATHS" \
    --datasets MIMIC-IV-ECG CSN --phase1-records "$WORK/phase1/a0_vs_a0prime" \
    --output-dir "$PHASE1B"
)
```

The first comparison selects the fixed 20,000 MIMIC-IV-ECG records. The second writes the summaries used for the published table. CSN needs the [MERL split files](../THIRD_PARTY.md) in `HeartLang/datasets/dataset_preprocess/CSN/`.

## VQ models

With `PHASE2` set to a finished run directory, aggregate the saved test predictions (six tasks, three label fractions, three seeds, two models):

```bash
export DIAGNOSTIC_JSON="$WORK/diagnostic_epoch30.json"
python HeartLang/scripts/a0prime/diagnostic_epoch30.py aggregate \
  --artifact-root "$PHASE2" --output "$DIAGNOSTIC_JSON"
```

To retrain the linear classifiers first, use `probe`. It reads the epoch-30 backbones, downstream caches, labels and splits. `plan` prints the conditions without running anything.

```bash
python HeartLang/scripts/a0prime/diagnostic_epoch30.py plan
python HeartLang/scripts/a0prime/diagnostic_epoch30.py probe \
  --artifact-root "$PHASE2" --output "$DIAGNOSTIC_JSON"
```

## Eight-axis models

Check the bundled reference sources without any data:

```bash
python experiments/heartlang-matched-three/reference/verify.py
```

Training and evaluation commands are in the [experiment guide](../experiments/heartlang-matched-three/README.md).

## Not included

Waveforms, record-level labels, caches, individual predictions and model weights are not published. Full training was not rerun from this public copy.
