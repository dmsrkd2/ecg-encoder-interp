# ECG tokenizer research

Session instructions and decisions are recorded in Korean in `DECISIONS.md`, and `EXPERIMENT_LOG.md`.

Use the session02 environment for the current pipeline; its pinned packages are recorded in `configs/session02/requirements.freeze.txt`. `requirements.txt` and `.venv` describe the earlier environment. Environments are not included in this repository.

Read the [audit](reports/audit_2026-10-22.md) and the development/test policy in 프로젝트 규칙 before running experiments. Historical training scripts may automatically evaluate held-out tests and must not be used as development entrypoints. The train-fold-only pipeline is documented in [configs/session08/README.md](configs/session08/README.md).

```bash
.envs/session02/bin/python -m unittest tests.test_pretrain08 -v
```

The original A/B/C runners and subsequent sessions are preserved for traceability. Their reports distinguish completed results, failed runs, and smoke checks. Smoke scores are not research results. Full historical tests require separately restored public dependencies and datasets; the pretraining tests above use synthetic inputs.

The benchmark backbone is adapted from `helme/ecg_ptbxl_benchmarking`; its license is retained in `src/backbones/BENCHMARK_LICENSE`. External repositories, exact local revisions, public weight addresses, and file hashes are recorded in [THIRD_PARTY.md](THIRD_PARTY.md). Restore dependencies to the documented paths under `data/` and `checkpoints/` rather than committing their contents.

Reviewed aggregate tables and figures are in [reports/artifacts](reports/artifacts/README.md). Datasets, caches, checkpoints, environments, per-record predictions, logs, cloned repositories, and paper copies remain local and ignored. [Repository preparation report](reports/repository_prepare_2026-10-22.md) lists the inclusion inventory and safety checks. The intended remote is `https://github.com/dmsrkd2/ecg-tokenizer.git`; preparation does not push or change remote visibility.
