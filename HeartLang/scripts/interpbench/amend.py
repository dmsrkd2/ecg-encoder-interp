"""Append the authorized fidelity-policy correction before new measurements."""
import csv
import json
from pathlib import Path
import shutil
import sys
import time

from common import DEFAULT_ROOT, identity, sha256, write_json
from grid import read_csv, write_csv


def main(root):
    original = root / "preregistration.json"
    before = original.read_bytes()
    registration = json.loads(before)
    if registration.get("amendments"):
        raise RuntimeError("Preserving an existing amendment")
    history = root / "preregistration_history/original.json"
    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("xb") as stream:
        stream.write(before)
    sys.path.insert(0, str(root / "interpbench"))
    from benchmark_v1.multiscale_sae import build_manifest_rows_from_specs, discover_layer_specs
    original_manifest = root / "results/multiscale_sae/training_manifest.csv"
    rows = read_csv(original_manifest)
    random = {name: name for name in ("heartlang_random_a0", "heartlang_random_v2own")}
    specs = discover_layer_specs(root, model_suffixes=random)
    extra = build_manifest_rows_from_specs(specs, root / "results/multiscale_sae", expansions=(1, 4, 16, 32))
    for index, row in enumerate(extra, start=len(rows)):
        row["task_index"] = index
    rows += extra
    if len(rows) != 300 or len({(row['model'], int(row['layer']), int(row['expansion_E']), int(row['seed'])) for row in rows}) != 300:
        raise ValueError("Amended grid must contain 300 distinct cells")
    destination = root / "results/multiscale_sae/training_manifest_amendment1.csv"
    if destination.exists():
        raise FileExistsError(destination)
    write_csv(destination, rows)
    references = [root / "interpbench/paper/sections/benchmark_design_multiscale.tex", root / "interpbench/docs/multiscale_sae_benchmark.md"]
    existing = [Path(row["metrics"]) for row in rows if Path(row["metrics"]).exists()]
    entry = {
        "id": "amendment1_all_cells_common_scale_auc", "authorized_unix": time.time(), **identity(),
        "previous_preregistration_sha256": sha256(history), "original_snapshot": str(history.relative_to(root)),
        "reason": "User corrected the original instructions: the official paper reports the fidelity-pass fraction, retains all cells for paired patient inference, and integrates all five common widths. Dead fraction is not a cell exclusion or stopping criterion.",
        "authorization": "User explicitly revoked the old E8 combined-fidelity majority stop and common-pass-only comparison; additionally authorized random backbones at all five widths for a 300-cell AUC comparison.",
        "timing": "Amended after observing all 30 original trained E8 cells (30/30 reconstruction R2>=0.90, 9/30 combined fidelity passes), before any remaining SAE width, random SAE, dense score, or patient bootstrap.",
        "superseded_rules": {"sae.stop": registration["sae"]["stop"],
                             "common_fidelity_pass_cell_exclusion": "Original wrappers restricted paired comparisons and decoder interpretation to fidelity-passing cells; this restriction is revoked."},
        "include_all_cells": True, "fidelity_role": "Descriptive fraction only: validation R2>=0.90 and dead<0.20. No filtering of patient bootstrap, accessibility, coverage, stability, or AUC.",
        "stop": {"metric": "validation recon_R2", "threshold": 0.90, "strict_majority": True,
                 "initial_checkpoint": "All 30 previously completed trained E8 cells: stop only if more than 15 have R2<0.90.",
                 "full_grid": "Stop the SAE instrument if more than 150 of the planned 300 cells have R2<0.90. An incomplete prefix is not treated as the final grid; an irreversible planned-grid majority may stop early. Dead fraction never stops execution.",
                 "scope": "SAE inference guard only; dense and random-initialization extraction are independent and continue."},
        "manifest": str(destination.relative_to(root)), "cells": 300, "models": ["heartlang_a0", "heartlang_v2own", "heartlang_random_a0", "heartlang_random_v2own"],
        "layers": [0, 3, 6, 8, 11], "expansions": [1, 4, 8, 16, 32], "sae_seeds": [4311, 4312, 4313],
        "unchanged_training": {"steps": 8000, "batch_size": 256, "learning_rate": .0003, "k": 96, "official_source_unchanged": True},
        "bootstrap": {"all_cells": True, "samples": 2000, "seed": 20260714, "same_patient_resamples": True},
        "auc": {"definition": "Official normalized trapezoidal area over log(E), E=[1,4,8,16,32], divided by log(32)-log(1). Average the same five depths and three fixed SAE seeds within each patient draw.",
                "metrics": ["recon_R2", "semantic_alignment", "concept_coverage_020", "seed decoder stability", "selected-subspace overlap"],
                "comparisons": "All pairwise model contrasts plus (trained v2-trained A0)-(random v2-random A0), using the same complete grid and patient resamples; no best-width selection.",
                "multiplicity": "Official paired_p_value and BH adjustment within each primary metric's six pairwise four-model contrasts; difference-of-differences separately labeled planned contrast."},
        "dense": "Run immediately, independently of SAE fidelity; alpha10 ridge, train-selected native coordinate, 20 shared random dictionaries, random backbone initializations 0/1/2.",
        "reproducibility": "Official signed decoder cosine Hungarian matching on up to 256 most active non-dead directions, 100 random permutations, all layer-width cells without fidelity exclusion.",
        "input_sha256": {str(path): sha256(path) for path in [original_manifest, destination, *references, *existing]},
    }
    registration["amendments"] = [entry]
    write_json(original, registration)
    write_json(root / "amendment1/config.json", {**identity(), "script_sha256": sha256(__file__),
               "original_preregistration_sha256": sha256(history), "amended_preregistration_sha256": sha256(original), "manifest_sha256": sha256(destination)})
    print("사전 등록 변경 이력 추가 완료: 기존 항목 보존, 300셀, 전 셀 비교, R²만 중단 판정", flush=True)


if __name__ == "__main__":
    main(DEFAULT_ROOT)
