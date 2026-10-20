# ECG tokenizer research

Session instructions and decisions are recorded in Korean in `DECISIONS.md`, and `EXPERIMENT_LOG.md`.

Use `.venv/bin/python`. The project venv reads the existing `ecg_vae` environment; `requirements.txt` records the resolved package versions. Dataset files, environments, logs, predictions, and checkpoints are ignored by git.

```bash
.venv/bin/python scripts/prepare.py
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/experiment_a.py --smoke
.venv/bin/python scripts/experiment_b.py --smoke
.venv/bin/python scripts/experiment_c.py --smoke
.venv/bin/python scripts/experiment_c.py --pipeline
# Run once from the project root; existing stage logs are preserved.
tmux new-session -d -s ecg-session-20261021 'cd /path/to/home/ecg-tokenizer && .venv/bin/python scripts/run_session.py > outputs/session.log 2>&1'
```

The runner keeps A, B, and C independent, records Korean timestamps/status and git revision in `outputs/session_status.jsonl`, and refreshes `reports/2026-10-21.md` after each transition. Full PTB-XL+ preparation uses the official public S3 mirror and checks file sizes and SHA256. C tasks run sequentially on an idle GPU, with a six-hour task cap. This is a one-seed audit; smoke scores are not research results.

The benchmark backbone is adapted from `helme/ecg_ptbxl_benchmarking` at the revision recorded in `LITERATURE.md`; its license is retained in `src/backbones/BENCHMARK_LICENSE`. BeatSync detection imports the cloned upstream function. Re-fetch the pinned upstream repositories into `data/` if reconstructing this checkout.
