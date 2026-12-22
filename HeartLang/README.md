# Beat segmentation and VQ models

[Project overview](../README.md) | [Reproduction](../docs/reproduction.md)

HeartLang with a changed input. The architecture is the same for both segmentations. `A0` is the original segmentation. `A0prime_v2` adds 12-lead detection, per-beat baseline correction and masking to each beat's own interval.

| Step | Source |
|---|---|
| Detection and segmentation | `QRSTokenizer.py`, `a0prime_tokenizer.py` |
| Preprocessing | `scripts/a0prime/datasets_io.py`, `prepare_downstream_npy.py` |
| Splits and caches | `scripts/phase2/`, `scripts/a0prime/cache_mimic.py` |
| Teacher, backbone, linear evaluation | `scripts/a0prime/experiment.py`, `run_*.py`, `engine_for_*.py` |
| Clinical accessibility | [scripts/interpbench](scripts/interpbench/README.md) |

Run from this directory:

```bash
python scripts/a0prime/experiment.py --help
python scripts/a0prime/prepare_downstream_npy.py --help
```

Set local paths in `configs/paths.yaml`. Training needs the raw datasets, split files and caches. `tests/` mixes checks on synthetic signals with checks that run only when the data is present.

HeartLang is used under its MIT license, see [LICENCE](LICENCE).
