"""Build an A0prime split cache directly from the MIMIC-IV-ECG ZIP or extracted tree."""
import argparse
from itertools import islice
import multiprocessing as mp
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import yaml
from QRSTokenizer import QRSTokenizer
from scripts.a0prime.cache import write_encoded_cache
from scripts.a0prime.datasets_io import load_record, mimic_split_records, read_paths


def encode(task):
    model, i, spec = task
    try:
        source = load_record(spec)
        return i, model.tokenize_record(source.data, source.nan_fraction, source.saturation_fraction), None
    except Exception as exc:
        return i, None, f"{type(exc).__name__}: {exc}"


def bounded_results(model, records, workers):
    tasks = ((model, i, spec) for i, spec in enumerate(records))
    if workers == 1:
        yield from map(encode, tasks)
        return
    # Linux fork shares the large ZIP member index; datasets_io opens an
    # independent seekable archive handle for each worker before reading.
    context = mp.get_context("fork") if sys.platform.startswith("linux") else mp.get_context()
    with context.Pool(workers) as pool:
        while batch := list(islice(tasks, 8 * workers)):
            yield from pool.imap(encode, batch, chunksize=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", "--tokenizer_variant", choices=["A0prime", "A0prime_v2"], default="A0prime")
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/a0prime.yaml",
                        help="A0prime YAML parameter overrides")
    parser.add_argument("--batch", type=int, required=True, help="Original 100100-record batch number, starting at 0")
    parser.add_argument("--split", choices=["train", "val"], required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-root", type=Path, help="Defaults to cache_root in the paths YAML")
    parser.add_argument("--limit", type=int, help="First N rows of the original split, under sample_first_N/")
    args = parser.parse_args()
    if args.workers < 1 or args.batch < 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive; batch must be nonnegative")
    root = read_paths(args.paths).get("MIMIC-IV-ECG", {}).get("root")
    if not root or not root.exists():
        parser.error("set MIMIC-IV-ECG.root in the paths YAML to the ZIP or extracted directory")
    settings = yaml.safe_load(args.paths.read_text()) or {}
    cache_root = Path(settings.get("cache_root") or "../datasets/ecg_datasets").expanduser()
    destination = (args.output_root.expanduser() if args.output_root
                   else args.paths.resolve().parent / cache_root).resolve()
    if args.limit is not None:
        destination = destination / f"sample_first_{args.limit}"
    destination = destination / ("MIMIC-IV_QRS_" + args.variant) / f"batch_{args.batch}"
    config = yaml.safe_load(args.config.expanduser().read_text())
    indices, records = mimic_split_records(root, args.batch, args.split, args.limit)
    model = QRSTokenizer(100, 256, 96, destination, args.split, list(range(12)),
                         tokenizer_variant=args.variant, config=config)
    results = bounded_results(model, records, args.workers)
    try:
        path = write_encoded_cache(model, len(records), results, manifest_indices=indices)
    finally:
        results.close()
    print(path)


if __name__ == "__main__":
    main()
