"""Adapt immutable HeartLang inputs and block means to the official format."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from common import DEFAULT_ROOT, PREVIOUS_ROOT, PROJECT, identity, sha256, write_json

HEARTLANG = PROJECT / "HeartLang"
sys.path.insert(0, str(HEARTLANG / "scripts/interp"))
sys.path.insert(0, str(HEARTLANG))


def rows(root):
    with (root / "results/manifest/split.csv").open() as stream:
        return list(csv.DictReader(stream))


def ordered_hash(records):
    return hashlib.sha256("\n".join(f"{row['ecg_id']}\t{row['split']}" for row in records).encode()).hexdigest()


def reserve(root, required):
    remaining = shutil.disk_usage(root).free - required
    if remaining < 15*1024**3:
        raise RuntimeError(f"Insufficient disk reserve: {remaining/1024**3:.2f} GiB")


def prepare(root, workers=4):
    from multiprocessing import Pool
    from prepare import fit_scaler, tokenize_row
    import yaml

    folder = root / "prepared"
    if (folder / "complete.json").exists():
        return
    if folder.exists():
        raise FileExistsError(f"Preserving incomplete input cache: {folder}")
    specification = json.loads((root / "preregistration.json").read_text())
    raw_folder = PREVIOUS_ROOT / "prepared/raw"
    raw_receipt = json.loads((raw_folder / "complete.json").read_text())
    if sha256(raw_folder / "data.npy") != raw_receipt["data_sha256"]:
        raise ValueError("Unscaled waveform cache hash differs")
    records = rows(root)
    ids = np.load(raw_folder / "record_ids.npy")
    lookup = {int(value): i for i, value in enumerate(ids)}
    source_rows = np.asarray([lookup[int(row["ecg_id"])] for row in records])
    split = np.asarray([row["split"] for row in records])
    raw = np.load(raw_folder / "data.npy", mmap_mode="r")
    reserve(root, len(records)*256*96*9 + len(records)*256*16 + int(sum(split == "train"))*1000*12*8)
    folder.mkdir()
    inputs = [root / "preregistration.json", root / "results/manifest/split.csv", raw_folder / "complete.json",
              raw_folder / "record_ids.npy", raw_folder / "invalid.npy", raw_folder / "saturation.npy",
              HEARTLANG / "configs/a0prime.yaml", HEARTLANG / "QRSTokenizer.py", HEARTLANG / "a0prime_tokenizer.py"]
    config = {**identity(), "input_sha256": {str(path): sha256(path) for path in inputs},
              "raw_data_sha256": raw_receipt["data_sha256"], "workers": workers,
              "scaler": specification["preprocessing"]["scaler"], "ordered_ecg_id_split_sha256": ordered_hash(records)}
    write_json(folder / "config.json", config)
    started = time.monotonic()
    scaler = fit_scaler(root, raw, source_rows[split == "train"], folder)
    write_json(folder / "scaler.json", {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                        "train_records": int(sum(split == "train")), "train_scalar_entries": int(scaler.n_samples_seen_)})
    settings = yaml.safe_load((HEARTLANG / "configs/a0prime.yaml").read_text())
    count = len(records)
    outputs = {}
    for arm in ("A0", "v2_own"):
        arm_folder = folder / arm
        arm_folder.mkdir()
        outputs[arm] = {name: np.lib.format.open_memmap(arm_folder / f"{name}.npy", "w+", dtype=dtype, shape=shape)
                        for name, dtype, shape in (("data", np.float32, (count, 256, 96)),
                                                  ("chans", np.int32, (count, 256)), ("times", np.int32, (count, 256)))}
    outputs["v2_own"]["own"] = np.lib.format.open_memmap(folder / "v2_own/own.npy", "w+", dtype=np.uint8, shape=(count, 256, 96))
    tasks = ((int(index), str(raw_folder), float(scaler.mean_[0]), float(scaler.scale_[0]), settings) for index in source_rows)
    with Pool(workers) as pool:
        for index, result in enumerate(pool.imap(tokenize_row, tasks, chunksize=16)):
            for arm, values in zip(("A0", "v2_own"), result):
                for name, value in zip(("data", "chans", "times"), values[:3]):
                    outputs[arm][name][index] = value
                if arm == "v2_own":
                    outputs[arm]["own"][index] = values[3]
            if (index+1) % 1000 == 0:
                print(f"공식 분할 전처리: {index+1}/{count}건", flush=True)
    for arrays in outputs.values():
        for array in arrays.values():
            array.flush()
    np.save(folder / "record_ids.npy", np.asarray([int(row["ecg_id"]) for row in records]))
    np.save(folder / "splits.npy", split)
    write_json(folder / "complete.json", {**identity(), "seconds": time.monotonic()-started,
                "config_sha256": sha256(folder / "config.json"), "scaler_sha256": sha256(folder / "scaler.json"),
                "ordered_ecg_id_split_sha256": ordered_hash(records),
                "files": {str(path.relative_to(folder)): sha256(path) for path in folder.rglob("*.npy")}})
    print("공식 train 정규화와 두 전처리 캐시 완료", flush=True)


def configure_torch():
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def load_model(arm, random_seed, device):
    import torch
    from model_io import checkpoint_path, load_backbone

    configure_torch()
    if random_seed is None:
        model, receipt = load_backbone(checkpoint_path(PREVIOUS_ROOT, arm, "backbone"), device)
        return model, receipt
    from modeling_finetune import HeartLang_finetune_base
    torch.manual_seed(random_seed)
    classifier = HeartLang_finetune_base(num_classes=5)
    initial_hash = state_hash(classifier.backbone.state_dict())
    classifier.backbone.lm_head = torch.nn.Identity()
    model = classifier.backbone.requires_grad_(False).to(device).eval()
    return model, {"initialization_seed": random_seed, "initial_backbone_sha256": initial_hash,
                   "hash_definition": "sorted state name/dtype/shape JSON followed by contiguous CPU tensor bytes; unused lm_head included"}


def register_hooks(model):
    states, handles = {}, []
    for layer in range(12):
        def capture(module, inputs, output, index=layer):
            states[index] = inputs[0] + output
        handles.append(model.transformer.layers[layer][1].register_forward_hook(capture))
    return states, handles


def input_batch(root, arm, indices, device):
    import torch
    folder = root / "prepared" / arm
    values = {name: torch.as_tensor(np.array(np.load(folder / f"{name}.npy", mmap_mode="r")[indices]), device=device,
                                   dtype=torch.float32 if name == "data" else torch.long)
              for name in ("data", "chans", "times")}
    if arm == "v2_own":
        values["data"] *= torch.as_tensor(np.array(np.load(folder / "own.npy", mmap_mode="r")[indices]), device=device, dtype=torch.float32)
    return values


def suffix(arm, random_seed):
    base = "a0" if arm == "A0" else "v2own"
    if random_seed is None:
        return "heartlang_"+base
    return f"heartlang_random_{base}" + (f"_init{random_seed}" if random_seed else "")


def extract(root, arm, random_seed, device, batch_size=32):
    import torch
    name = suffix(arm, random_seed)
    output = root / "results/probe_features" / name
    if (output / "complete.json").exists():
        return
    if output.exists():
        raise FileExistsError(f"Preserving incomplete feature atlas: {output}")
    records = rows(root)
    reserve(root, len(records)*768*4*12)
    output.mkdir(parents=True)
    model, receipt = load_model(arm, random_seed, device)
    if random_seed is not None:
        for other in (root / "results/probe_features").glob("heartlang_random_*/config.json"):
            other_receipt = json.loads(other.read_text()).get("model_receipt", {})
            if other_receipt.get("initialization_seed") == random_seed and other_receipt["initial_backbone_sha256"] != receipt["initial_backbone_sha256"]:
                raise ValueError("Matched random initial weights differ between input variants")
    config = {**identity(), "model": name, "arm": arm, "device": device, "batch_size": batch_size,
              "model_receipt": receipt, "layers": list(range(12)), "dtype": "float32",
              "input_sha256": {str(path): sha256(path) for path in (root / "preregistration.json", root / "prepared/complete.json")},
              "ordered_ecg_id_split_sha256": ordered_hash(records)}
    if random_seed is None:
        from model_io import checkpoint_path
        path = checkpoint_path(PREVIOUS_ROOT, arm, "backbone")
        config["input_sha256"][str(path)] = sha256(path)
    write_json(output / "config.json", config)
    states, handles = register_hooks(model)
    matrices = {layer: np.lib.format.open_memmap(output / f"layer_{layer:02d}_mean.npy", "w+", dtype=np.float32, shape=(len(records), 768)) for layer in range(12)}
    maximum_error, started = 0., time.monotonic()
    with torch.inference_mode():
        for first in range(0, len(records), batch_size):
            last = min(first+batch_size, len(records))
            values = input_batch(root, arm, slice(first, last), device)
            final = model(values["data"], in_chan_matrix=values["chans"], in_time_matrix=values["times"], return_all_tokens=True)
            error = float((model.norm_layer(states[11])-final).abs().max())
            maximum_error = max(maximum_error, error)
            if error != 0:
                raise RuntimeError(f"Post-block residual hook parity failed: {error}")
            mask = values["chans"] > 0
            if not bool(mask.any(1).all()):
                raise ValueError("A record contains no nonpadding word")
            for layer, matrix in matrices.items():
                value = (states[layer][:, 1:] * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                matrix[first:last] = value.cpu().numpy()
            if first % (batch_size*50) == 0:
                print(f"{name}: 12층 기록 평균 {last}/{len(records)}건", flush=True)
    for handle in handles:
        handle.remove()
    for matrix in matrices.values():
        matrix.flush()
    with (output / "records.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("ecg_id", "split", "model", "shard_name", "row_in_shard"), lineterminator="\n")
        writer.writeheader()
        writer.writerows({"ecg_id": row["ecg_id"], "split": row["split"], "model": name, "shard_name": name, "row_in_shard": i} for i, row in enumerate(records))
    with (output / "features.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("feature", "file", "shape", "aggregation"), lineterminator="\n")
        writer.writeheader()
        writer.writerows({"feature": f"layer_{layer:02d}_mean", "file": str((output / f"layer_{layer:02d}_mean.npy").relative_to(root)),
                          "shape": str((len(records), 768)), "aggregation": "token_mean"} for layer in range(12))
    write_json(output / "complete.json", {**identity(), "config_sha256": sha256(output / "config.json"), "seconds": time.monotonic()-started,
                "hook_parity_max_absolute_error": maximum_error, "ordered_ecg_id_split_sha256": ordered_hash(records),
                "files": {str(path.relative_to(output)): sha256(path) for path in output.glob("*.npy")}})
    print(f"{name} 추출 완료: {time.monotonic()-started:.1f}초", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "extract"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--arm", choices=("A0", "v2_own"))
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root.resolve())
    else:
        extract(args.root.resolve(), args.arm, args.random_seed, args.device, args.batch_size)
