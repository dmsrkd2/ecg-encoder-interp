"""Describe preregistered train-token activation extremes without tuning."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from adapter import input_batch, load_model, register_hooks, reserve, rows, suffix
from common import DEFAULT_ROOT, identity, sha256, write_json


def write_csv(path, data):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def main(root, arm, device, batch_size=32):
    import torch

    name = suffix(arm, None)
    output = root / "outliers" / name
    if (output / "complete.json").exists():
        return
    if output.exists():
        raise FileExistsError(output)
    records = rows(root)
    train = np.flatnonzero([row["split"] == "train" for row in records])
    selected = np.sort(np.random.default_rng(20260714).choice(train, 2000, replace=False))
    channels = np.load(root / "prepared" / arm / "chans.npy", mmap_mode="r")[selected]
    times = np.load(root / "prepared" / arm / "times.npy", mmap_mode="r")[selected]
    valid = channels > 0
    counts = valid.sum(1)
    offsets = np.r_[0, counts.cumsum()]
    tokens = int(offsets[-1])
    reserve(root, tokens*768*4*12 + 1024**3)
    output.mkdir(parents=True)
    scratch = output / "scratch"
    scratch.mkdir()
    model, receipt = load_model(arm, None, device)
    specification = json.loads((root / "preregistration.json").read_text())["outliers"]
    write_json(output / "config.json", {**identity(), "settings": specification, "arm": arm, "device": device,
                 "batch_size": batch_size, "nonpadding_tokens": tokens, "scratch_bytes": tokens*768*4*12,
                 "model_receipt": receipt, "selected_row_indices_sha256": __import__("hashlib").sha256(selected.tobytes()).hexdigest(),
                 "input_sha256": {str(path): sha256(path) for path in (root / "preregistration.json", root / "prepared/complete.json", root / "results/probe_features" / name / "complete.json")}})
    print(f"{name} 이상치 진단: train 2,000건, {tokens}개 단어, 임시 저장 {tokens*768*4*12/1024**3:.2f} GiB", flush=True)
    states, handles = register_hooks(model)
    matrices = {layer: np.lib.format.open_memmap(scratch / f"layer_{layer:02d}.npy", "w+", dtype=np.float32, shape=(tokens, 768)) for layer in range(12)}
    started = time.monotonic()
    with torch.inference_mode():
        for first in range(0, len(selected), batch_size):
            last = min(first+batch_size, len(selected))
            values = input_batch(root, arm, selected[first:last], device)
            model(values["data"], in_chan_matrix=values["chans"], in_time_matrix=values["times"], return_all_tokens=True)
            mask = values["chans"] > 0
            for layer, matrix in matrices.items():
                matrix[offsets[first]:offsets[last]] = states[layer][:, 1:][mask].cpu().numpy()
            if first % (batch_size*20) == 0:
                print(f"{name} 이상치 토큰 추출: {last}/2000건", flush=True)
    for handle in handles:
        handle.remove()
    del states, model
    torch.cuda.empty_cache()
    for matrix in matrices.values():
        matrix.flush()
    first_word = (valid.cumsum(1) == 1)[valid]
    adjacent = np.zeros_like(valid)
    adjacent[:, 1:] |= ~valid[:, :-1]
    adjacent[:, :-1] |= ~valid[:, 1:]
    adjacent = adjacent[valid]
    lead_ids, time_ids = channels[valid], times[valid]
    summary, dimensions, positions, scratch_hashes = [], [], [], {}
    for layer, matrix in matrices.items():
        scratch_hashes[f"layer_{layer:02d}.npy"] = sha256(scratch / f"layer_{layer:02d}.npy")
        flagged_tokens = np.zeros(tokens, dtype=bool)
        flagged_dimensions, max_finite_ratio, infinite_count = 0, 0., 0
        for first in range(0, 768, 16):
            absolute = np.abs(np.asarray(matrix[:, first:first+16]))
            medians, maxima = np.median(absolute, axis=0), absolute.max(0)
            ratios = np.divide(maxima, medians, out=np.where(maxima > 0, np.inf, 0.).astype(np.float64), where=medians > 0)
            flagged = ratios > 100
            flagged_dimensions += int(flagged.sum())
            infinite_count += int(np.isinf(ratios).sum())
            finite = ratios[np.isfinite(ratios)]
            max_finite_ratio = max(max_finite_ratio, float(finite.max(initial=0)))
            flagged_tokens |= (absolute > 100*medians).any(1)
            for j in range(len(ratios)):
                dimensions.append({"model": name, "layer": layer, "dimension": first+j,
                                   "max_abs": float(maxima[j]), "median_abs": float(medians[j]),
                                   "ratio": float(ratios[j]) if np.isfinite(ratios[j]) else "inf",
                                   "ratio_above_100": bool(flagged[j])})
        summary.append({"model": name, "layer": layer, "records": 2000, "tokens": tokens,
                        "flagged_dimensions": flagged_dimensions, "flagged_tokens": int(flagged_tokens.sum()),
                        "flagged_token_fraction": float(flagged_tokens.mean()), "max_finite_ratio": max_finite_ratio,
                        "infinite_ratio_dimensions": infinite_count})
        for category, labels in (("first_word", first_word), ("padding_adjacent", adjacent), ("lead_id", lead_ids), ("time_id", time_ids)):
            for value in np.unique(labels):
                mask = labels == value
                positions.append({"model": name, "layer": layer, "category": category, "value": int(value),
                                  "all_tokens": int(mask.sum()), "flagged_tokens": int((mask & flagged_tokens).sum()),
                                  "flagged_fraction": float(flagged_tokens[mask].mean())})
        print(f"{name} 층 {layer} 이상치 집계: 차원 {flagged_dimensions}/768, 단어 {int(flagged_tokens.sum())}/{tokens}", flush=True)
    write_csv(output / "layers.csv", summary)
    write_csv(output / "dimensions.csv", dimensions)
    write_csv(output / "positions.csv", positions)
    write_json(output / "complete.json", {**identity(), "config_sha256": sha256(output / "config.json"), "seconds": time.monotonic()-started,
                 "scratch_sha256": scratch_hashes, "scratch_disposition": "Disposable diagnostic token memmaps removed only after aggregation and checksum receipt.",
                 "outputs": {path.name: sha256(path) for path in output.glob("*.csv")}})
    matrices.clear()
    del matrix
    for path in scratch.glob("*.npy"):
        path.unlink()
    scratch.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--arm", choices=("A0", "v2_own"), required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    main(args.root.resolve(), args.arm, args.device)
