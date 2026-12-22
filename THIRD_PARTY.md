# Third-party code and data

This repository contains our own code and code from other projects. There is no single license for the whole repository. Included third-party code keeps its original copyright and license.

| Component | Source and version | License |
|---|---|---|
| HeartLang | [PKUDigitalHealth/HeartLang](https://github.com/PKUDigitalHealth/HeartLang), `a08afd8117e813fee212a1ac283db4a7140a4669` | [MIT](HeartLang/LICENCE) |
| PTB-XL benchmark label aggregation | [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa` | [GPLv3](HeartLang/datasets/dataset_preprocess/PTBXL/ecg_ptbxl_benchmarking/LICENSE) |
| ECG-InterpBench | [JayDuan123/2027-kdd-ECG-InterpBench](https://github.com/JayDuan123/2027-kdd-ECG-InterpBench), `de4e19d9ee8786eadef9d6530a01d585f933e8fc` | Not bundled. Clone it separately |
| HeartLang copies used by the eight-axis experiment | [reference/](experiments/heartlang-matched-three/reference/verify.py), `70a732c` and `004dc90` | Original licenses kept in both copies |
| CPSC2018 and CSN splits | [MERL-ICML2024](https://github.com/cheliu-computation/MERL-ICML2024/tree/2a38649285e16eff75b69aeb64f2366b380c1a9e), `2a38649285e16eff75b69aeb64f2366b380c1a9e` | Split files not bundled |

## Data

[PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/), CPSC2018, [CSN](https://physionet.org/content/ecg-arrhythmia/1.0.0/) and [MIMIC-IV-ECG 1.0](https://physionet.org/content/mimic-iv-ecg/1.0/). Each dataset has its own terms and access procedure. Waveforms, record-level labels, caches, predictions and trained weights are not included in the current files.

## Images

`docs/assets/beat-tokenization.png` is a schematic, not a patient record. `docs/assets/ecg-example.png` shows a public PTB-XL waveform. The SVG figures are drawn from the published aggregates.
