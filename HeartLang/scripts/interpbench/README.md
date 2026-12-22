# Clinical accessibility with ECG-InterpBench

[Metric definitions](../../../docs/methods.md) | [Scores](../../../docs/results/clinical_accessibility.csv)

How well can 49 automatic PTB-XL measurements be read from single features of the backbone? We compare the two pretrained VQ backbones (`A0`, `A0prime_v2`) with two random backbones that share the same initial weights. Each model has 75 cells: 5 layers, 5 SAE widths and 3 SAE seeds.

## Redraw the figure

Run from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/render_demo.py
```

## Recompute scores and intervals

This needs a finished run directory, Python 3.11 and NumPy 2.3.5.

| Input in the run directory | Used for |
|---|---|
| `preregistration.json` and the CSV named in its last amendment | The 300 cells and their metric files |
| `interpbench/` | Pinned official code and `configs/concepts.csv` |
| `results/multiscale_sae/patient_bootstrap/task_*/test_patient_bootstrap.{json,npz}` | Estimates and 2,000 paired patient resamples per cell |
| `results/audit_*/stability_model_profiles.csv`, `dense/*/layer_*/summary.csv` | Seed stability and dense controls |

```bash
IB_ROOT="$PWD/outputs/heartlang-interpbench"
IB_PY="$IB_ROOT/venv/bin/python"
"$IB_PY" -B HeartLang/scripts/interpbench/summarize_all.py \
  --root "$IB_ROOT" --output-dir "$PWD/outputs/clinical-summary-replay"
```

- `model_auc.csv`: rows with `family=ALL` and `metric=semantic_alignment` are the published scores.
- `model_contrasts.csv`: paired differences between models. They cannot be rebuilt from the per-model intervals.

To rebuild the full report, use a working copy of the run directory. It writes to `report/` in that copy and to `HeartLang/reports/` in this checkout.

```bash
IB_WORK="$PWD/outputs/heartlang-interpbench-work"
"$IB_PY" -B HeartLang/scripts/interpbench/report.py --root "$IB_WORK"
```

## Run from raw signals

You need PTB-XL 1.0.3, PTB-XL+ 1.0.1, the official patient split, the two VQ checkpoints and the preprocessing caches.

```bash
IB_WORK="$PWD/outputs/heartlang-interpbench-work"
mkdir -p "$IB_WORK"
python3.11 -m venv "$IB_WORK/venv"
"$IB_WORK/venv/bin/python" -m pip install -r HeartLang/scripts/interpbench/requirements.txt
git clone https://github.com/JayDuan123/2027-kdd-ECG-InterpBench "$IB_WORK/interpbench"
git -C "$IB_WORK/interpbench" checkout --detach de4e19d9ee8786eadef9d6530a01d585f933e8fc
"$IB_WORK/venv/bin/python" -m pip install -e "$IB_WORK/interpbench" -c HeartLang/scripts/interpbench/requirements.txt
```

| Step | Code |
|---|---|
| Register data and runs | [manifest.py](manifest.py), [preregister.py](preregister.py), [amend.py](amend.py) |
| Preprocess and extract layer representations | [adapter.py](adapter.py), [../interp/prepare.py](../interp/prepare.py), [../interp/model_io.py](../interp/model_io.py) |
| Train SAEs and controls | [grid.py](grid.py), [resume_run.py](resume_run.py) |
| Bootstrap and audit | [postprocess.py](postprocess.py) |

`resume_run.py` continues a registered run and expects the first SAE stage and the 300-cell amendment to be done. `adapter.py` reads waveform caches from `outputs/heartlang-interpretability/prepared/raw/`. Generated reports are in Korean.
