<div align="center">

# Beat Segmentation and Clinical Axes for ECG Encoders

**Improving beat detection and pretraining targets in a beat-based ECG Transformer**

<img src="docs/assets/beat-tokenization.png" width="860" alt="Schematic of beat segmentation. Top: one token per beat. Bottom: a false detection splits one beat into two tokens.">

<sub>Top: one token per beat. Bottom: a T wave detected as a beat, which splits one beat into two tokens.</sub>

</div>

## Overview

[HeartLang](https://github.com/PKUDigitalHealth/HeartLang) splits an ECG into heartbeats and uses each beat as a token. It detects beats from the first lead only. On 20,000 MIMIC-IV-ECG records, this gave about twice the reference heart rate in 9.4% of cases, which is what happens when one beat is detected as two.

This project keeps the HeartLang architecture and studies two changes:

1. **Beat segmentation.** Detect beats from all usable leads instead of one, correct the baseline per beat, and give the teacher the real waveform around each beat instead of zero padding.
2. **Pretraining target.** Predict eight clinical measurements per beat instead of a discrete VQ code.

We trained all four combinations under the same conditions. The model with both changes had the highest AUROC on all six diagnostic tasks when all training labels were used.

## Method

<table>
<tr><th></th><th>Original</th><th>Ours</th></tr>
<tr><td><b>Beat detection</b></td><td>First lead only</td><td>Combined energy of all leads that pass quality checks</td></tr>
<tr><td><b>Baseline</b></td><td>As recorded</td><td>Corrected per lead and per beat</td></tr>
<tr><td><b>Teacher input</b></td><td>The beat's own interval, zero-padded</td><td>Real neighboring waveform instead of zeros, with loss only on the beat's own interval</td></tr>
<tr><td><b>Backbone input</b></td><td colspan="2" align="center">The beat's own interval, zero-padded</td></tr>
<tr><td><b>Pretraining target</b></td><td>VQ codebook index</td><td>RR interval, P/QRS/T axes, P duration, PR segment, QRS duration, JT interval</td></tr>
</table>

A teacher first learns the beat representation (100 epochs, 80,004 records). A Transformer backbone then predicts the teacher's output for masked beats (30 epochs, 720,031 records). Both use MIMIC-IV-ECG. All four models share the same data, effective batch size and schedule, and are evaluated with a linear classifier on the frozen backbone.

## Results

### Beat detection

![Heart-rate error, double-rate detection and token overflow before and after](docs/assets/detection-improvement.svg)

<!-- BEGIN generated: detection -->

On 20,000 MIMIC-IV-ECG records, heart-rate error fell from 14.14 to 1.45 bpm, and records read at about twice the true rate from 9.44 to 0.06%. On CSN, records exceeding the 256-token limit fell from 21.22 to 9.66%.

<!-- END generated: detection -->

<details>
<summary>Example from PTB-XL</summary>

<img src="docs/assets/ecg-example.png" width="900" alt="PTB-XL waveform. Red triangles: original detections. Green marks: dataset reference positions.">

Red triangles are the original detections, and green marks are the reference beat positions in the dataset.

</details>

### Diagnosis

![Test macro-AUROC of the four models on six tasks](docs/assets/diagnostic-comparison.svg)

<!-- BEGIN generated: comparison -->

Test macro-AUROC with all training labels, classifier seed 0:

| Task | Original + VQ | Improved + VQ | Original + 8 axes | Improved + 8 axes |
|---|---:|---:|---:|---:|
| PTB-XL superclass | 0.875 | 0.887 | 0.883 | **0.899** |
| PTB-XL subclass | 0.872 | 0.892 | 0.896 | **0.920** |
| PTB-XL form | 0.802 | 0.815 | 0.811 | **0.841** |
| PTB-XL rhythm | 0.881 | 0.888 | 0.891 | **0.913** |
| CPSC2018 | 0.775 | 0.903 | 0.831 | **0.921** |
| CSN | 0.889 | 0.909 | 0.902 | **0.925** |

Improved segmentation with eight axes ranks first in 6/6 tasks with 100% of the labels, 6/6 with 10% and 4/6 with 1%. [All 18 conditions](docs/results/paper8_comparison.csv)

<!-- END generated: comparison -->

<details>
<summary>Segmentation effect over three classifier seeds, with confidence intervals</summary>

VQ models only. AUROC is the mean over classifier seeds 0, 1 and 2.

<!-- BEGIN generated: diagnostic -->

| Task | 100% labels, original | 100% labels, improved | 1% labels, original | 1% labels, improved |
|---|---:|---:|---:|---:|
| PTB-XL superclass | 0.875 | 0.887 | 0.767 | 0.799 |
| PTB-XL subclass | 0.871 | 0.892 | 0.670 | 0.720 |
| PTB-XL form | 0.801 | 0.813 | 0.613 | 0.645 |
| PTB-XL rhythm | 0.880 | 0.887 | 0.626 | 0.702 |
| CPSC2018 | 0.774 | 0.902 | 0.594 | 0.710 |
| CSN | 0.890 | 0.908 | 0.716 | 0.704 |

With 100% of the labels, improved segmentation scores higher on 6/6 tasks, and the 95% interval of the difference lies above 0 on 4/6. With 1%, it scores higher on 5/6. [Differences and intervals](docs/results/diagnostic_performance.csv)

<!-- END generated: diagnostic -->

</details>

### Clinical information in the representation

We used [ECG-InterpBench](https://github.com/JayDuan123/2027-kdd-ECG-InterpBench) to measure how strongly individual features of the two VQ models correlate with 49 clinical measurements.

<img src="docs/assets/clinical-accessibility.svg" width="720" alt="Clinical accessibility for original and improved segmentation, random and pretrained weights">

<!-- BEGIN generated: clinical -->

With random weights, the score is 0.302 for the original segmentation and 0.385 for the improved one. Pretraining the improved model gives 0.383 (difference from random weights: 95% CI [-0.0056, 0.0015]). For the improved model, we could not detect a change from pretraining.

<!-- END generated: clinical -->

The improved segmentation scored higher even with random weights, which suggests that much of this score comes from the input itself.

## Limitations

- The four-model comparison uses one pretraining run per model and one classifier seed. Confidence intervals exist only for the segmentation effect between the two VQ models.
- The improved segmentation bundles several changes. We did not measure each one separately.
- Heart-rate error uses the ECG machine's value as reference, not manual beat annotation.
- Clinical accessibility was measured only for the VQ models. It shows that information can be read out, not that the model uses it for diagnosis.

## Repository

```text
HeartLang/                            Segmentation, training and interpretability code (VQ models)
experiments/heartlang-matched-three/  Eight-axis models and the four-model comparison
scripts/                              Rebuild the figures and check the numbers in this README
docs/                                 Methods, reproduction guide and result tables
```

| To see | Go to |
|---|---|
| Improved segmentation | [a0prime_tokenizer.py](HeartLang/a0prime_tokenizer.py) |
| Eight-axis training and evaluation | [experiments/heartlang-matched-three](experiments/heartlang-matched-three/README.md) |
| Interpretability evaluation | [HeartLang/scripts/interpbench](HeartLang/scripts/interpbench/README.md) |
| Metric definitions and statistics | [docs/methods.md](docs/methods.md) |

In the code, `A0` is the original segmentation and `A0prime_v2` (`v2`) is the improved one.

## Quick check

No ECG data, GPU or weights needed (Python 3.10+):

```bash
pip install -r requirements.txt
python scripts/reproduce_readme.py --check   # numbers above match the result tables
python scripts/render_demo.py                # redraw the figures
```

Training from raw ECG needs the datasets below. See [docs/reproduction.md](docs/reproduction.md).

## Team

**Eunkang Bu** and **Jeonghyeon An**, Department of Computer Science and Engineering, Konkuk University.

## Data and licenses

We used MIMIC-IV-ECG, PTB-XL, PTB-XL+, CPSC2018 and CSN. No waveforms, record-level labels, predictions or weights are included. The code builds on HeartLang (MIT) and includes a label-aggregation module from the PTB-XL benchmark (GPLv3). Sources, versions and licenses are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
