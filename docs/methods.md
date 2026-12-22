# Methods

Definitions behind the numbers in the [README](../README.md).

## Segmentation

The original segmentation (`A0`) is HeartLang's own input. The improved one (`A0prime_v2`, or `v2`) combines 12-lead beat detection, per-beat baseline correction, teacher inputs filled with the real neighboring waveform, and input and reconstruction loss restricted to each beat's own interval. These changes were applied together, so the comparison does not show the effect of each one.

- **Heart-rate error** is measured on a fixed cohort of 20,000 MIMIC-IV-ECG records (seed 0). The reference is the heart rate computed from the machine RR interval, not manual annotation. Records with a valid heart rate: 19,901 (original) and 19,954 (improved).
- **Double-rate detection** means detected/reference heart rate is between 1.7 and 2.3: 1,878/19,901 and 12/19,954.
- **Token overflow** is the share of 23,026 CSN records with more than 256 tokens: 4,887 and 2,224. Overflow does not necessarily remove a whole lead.
- `beat-tokenization.png` is a schematic. `ecg-example.png` shows a public PTB-XL waveform.

## Four-model comparison

Each segmentation is paired with two targets. VQ backbones predict the discrete code of masked patches. Eight-axis backbones predict the coordinates from a frozen teacher that was trained to reconstruct the waveform and regress RR interval, P, QRS and T axes, P duration, PR segment, QRS duration and JT interval. Both eight-axis models use the same coordinate scaling, fitted on the original-segmentation teacher split.

- Teacher: 100 epochs on 80,004 records of the MIMIC-IV-ECG validation split. Backbone: 720,031 records of the training split, epoch 30 of a 200-epoch learning-rate schedule. Effective batch size is 512 for all four models.
- Evaluation: linear classifier on the frozen backbone, seed 0, checkpoint chosen on validation data. Four PTB-XL tasks, CPSC2018 and CSN with 100%, 10% and 1% of the training labels, 18 conditions in total. All models use the same splits, test records and labels.
- `*_primary_macro_auroc` averages labels with at least 10 positive and 1 negative test records. `*_all_label_macro_auroc` averages every label and is empty if any AUROC is undefined.
- Improved segmentation with eight axes ranks first in 16 of 18 conditions. This is a ranking of single-seed scores without confidence intervals. [Full table](results/paper8_comparison.csv)

## Segmentation effect over three seeds

The two VQ models were also evaluated with classifier seeds 0, 1 and 2. The backbones are the same as above. [Table](results/diagnostic_performance.csv)

- Reported AUROC is the mean of the three seeds.
- For the 95% interval of the difference, predictions are first averaged over seeds, then the improved minus original AUROC is computed. It can differ slightly from the difference of the reported means.
- The interval comes from 2,000 paired bootstrap resamples of test records. Resamples with an undefined AUROC are dropped, which leaves 1,999 for CSN and 2,000 for the other tasks.
- With all labels, the interval lies above 0 for CPSC2018, CSN, PTB-XL superclass and subclass, and includes 0 for form and rhythm. With 1% of the labels, improved segmentation scored lower on CSN.

## Clinical accessibility

We follow ECG-InterpBench at commit `de4e19d9ee8786eadef9d6530a01d585f933e8fc`, with its PTB-XL split of 15,149/3,325/3,325 records. This split differs from the folds used for diagnosis.

- 49 automatically measured concepts, layers 0/3/6/8/11, sparse autoencoder (SAE) expansion 1/4/8/16/32, three SAE seeds. That is 75 cells per model and 300 in total, all included.
- For each concept, the best-matching SAE feature is chosen on the training split. Its absolute Pearson correlation is measured on the test split and averaged over concepts.
- The score is the normalized area under this value over log SAE width. It is a correlation, not a diagnostic AUROC.
- Intervals come from 2,000 bootstrap resamples of 2,862 test patients, paired across models.

| Comparison | Difference | 95% CI |
|---|---:|---:|
| Improved vs original, pretrained | +0.0506 | [0.0444, 0.0571] |
| Improved vs original, random weights | +0.0830 | [0.0750, 0.0910] |
| Pretrained vs random, improved | -0.0023 | [-0.0056, 0.0015] |

Accessibility describes whether a measurement can be read from a single feature. It does not show that the model uses it for diagnosis, or that pretraining is useless. [All contrasts](results/sources/model_contrasts.csv)

Source files and hashes are recorded in [provenance.json](results/provenance.json).
