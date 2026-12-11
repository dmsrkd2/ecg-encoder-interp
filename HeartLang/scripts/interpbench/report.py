"""Summarize official outputs without introducing new readout measurements."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import quote

import numpy as np

from common import DEFAULT_ROOT, PROJECT, identity, sha256, write_json
from grid import read_csv, write_csv
from policy import active_manifest, revised


def report_image(root, filename):
    path = root / "report" / filename
    return quote(os.path.relpath(path, PROJECT / "HeartLang/reports"))


def table(rows, fields):
    if not rows:
        return "아직 완료된 결과가 없다."
    return "\n".join(["| "+" | ".join(fields)+" |", "| "+" | ".join("---" for _ in fields)+" |"]+
                     ["| "+" | ".join(f"{row.get(key, ''):.4f}" if isinstance(row.get(key), float) else str(row.get(key, "")) for key in fields)+" |" for row in rows])


def collect(root):
    path = active_manifest(root)
    if not path.exists():
        return [], []
    manifest, cells = read_csv(path), []
    for row in manifest:
        metrics = Path(row["metrics"])
        if not metrics.exists():
            continue
        payload = json.loads(metrics.read_text())
        if payload.get("status") != "complete" or payload.get("config_hash") != row["config_hash"]:
            raise ValueError("Report metrics do not match their original manifest")
        validation, test = payload["validation"], payload["test"]
        cells.append({"model": row["model"], "layer": int(row["layer"]), "E": int(row["expansion_E"]), "seed": int(row["seed"]),
                      "val_R2": validation["recon_R2"], "val_dead": validation["dead_fraction"], "val_L0": validation["mean_l0"],
                      "fidelity_pass": validation["recon_R2"] >= .90 and validation["dead_fraction"] < .20,
                      "test_R2": test["recon_R2"], "test_dead": test["dead_fraction"], "test_L0": test["mean_l0"],
                      "test_abs_r": test["mean_train_selected_abs_correlation"], "test_coverage": test["coverage_abs_r_ge_0_20"],
                      "task_index": int(row["task_index"])})
    return manifest, cells


def paired(root, manifest, cells):
    previous_path = sys.path[:]
    try:
        # The host repository has a regular scripts package, unlike the official namespace.
        sys.path[:] = [str(root / "interpbench")] + [entry for entry in previous_path if Path(entry or ".").resolve() != PROJECT]
        from scripts.summarize_multiscale_sae_patient_bootstrap import interval
    finally:
        sys.path[:] = previous_path
    family_by_concept = {row["concept_id"]: row["family"] for row in read_csv(root / "interpbench/configs/concepts.csv") if row["main"] == "yes"}
    by_key = {(row["model"], int(row["layer"]), int(row["expansion_E"]), int(row["seed"])): row for row in manifest}
    valid = {(cell["model"], cell["layer"], cell["E"], cell["seed"]): cell["fidelity_pass"] for cell in cells}
    groups, raw, design_hashes = {}, [], set()
    for random, layer, expansion, seed in itertools.product((False, True), (0, 3, 6, 8, 11), (1, 4, 8, 16, 32), (4311, 4312, 4313)):
        if random and expansion != 8:
            continue
        models = ("heartlang_random_a0", "heartlang_random_v2own") if random else ("heartlang_a0", "heartlang_v2own")
        keys = [(model, layer, expansion, seed) for model in models]
        if not all(valid.get(key, False) for key in keys):
            continue
        rows = [by_key[key] for key in keys]
        folder = root / "results/multiscale_sae/patient_bootstrap"
        paths = [folder / f"task_{int(row['task_index']):06d}/test_patient_bootstrap.npz" for row in rows]
        if not all(path.exists() for path in paths):
            continue
        metas = [json.loads(path.with_suffix(".json").read_text()) for path in paths]
        design_hashes.update(meta["bootstrap_design_hash"] for meta in metas)
        if len(design_hashes) != 1:
            raise ValueError("Cross-model patient bootstrap designs differ")
        for key in ("patient_id_hash", "patient_cluster_hash", "bootstrap_design_hash", "patient_bootstrap_protocol", "bootstrap_samples", "bootstrap_seed"):
            if metas[0][key] != metas[1][key]:
                raise ValueError(f"Paired patient bootstrap invariant differs: {key}")
        with np.load(paths[0]) as a, np.load(paths[1]) as v:
            names = a["concept_names"].tolist()
            if names != v["concept_names"].tolist():
                raise ValueError("Bootstrap concept order differs")
            for family in ["ALL", "RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"]:
                mask = np.asarray([family == "ALL" or family_by_concept[name] == family for name in names])
                for metric in ("abs_r", "coverage"):
                    arrays, observed = [], []
                    for source in (a, v):
                        correlations = np.abs(source["concept_correlation"][:, mask])
                        point = np.abs(source["observed_concept_correlation"][mask])
                        arrays.append((correlations if metric == "abs_r" else correlations >= .20).mean(1))
                        observed.append(float((point if metric == "abs_r" else point >= .20).mean()))
                    difference = arrays[1]-arrays[0]
                    low, high = interval(difference)
                    kind = "random_init0" if random else "trained"
                    raw.append({"comparison": kind, "layer": layer, "E": expansion, "seed": seed, "family": family, "metric": metric,
                                "A0": observed[0], "v2": observed[1], "v2_minus_A0": observed[1]-observed[0], "CI_low": low, "CI_high": high,
                                "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("v2가 높음" if low > 0 else "A0가 높음")})
                    groups.setdefault((kind, layer, expansion, family, metric), []).append((observed, arrays, seed))
    averaged = []
    for (kind, layer, expansion, family, metric), values in groups.items():
        point = np.mean([value[0] for value in values], axis=0)
        distribution = np.mean([value[1] for value in values], axis=0)
        low, high = interval(distribution[1]-distribution[0])
        averaged.append({"comparison": kind, "layer": layer, "E": expansion, "family": family, "metric": metric, "paired_seeds": len(values),
                         "A0": float(point[0]), "v2": float(point[1]), "v2_minus_A0": float(point[1]-point[0]), "CI_low": low, "CI_high": high,
                         "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("v2가 높음" if low > 0 else "A0가 높음")})
    did, overall = [], []
    for layer, family, metric in itertools.product((0, 3, 6, 8, 11), ("ALL", "RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"), ("abs_r", "coverage")):
        trained = {item[2]: item for item in groups.get(("trained", layer, 8, family, metric), [])}
        random = {item[2]: item for item in groups.get(("random_init0", layer, 8, family, metric), [])}
        shared = sorted(trained.keys() & random.keys())
        if not shared:
            continue
        t_point = np.asarray([trained[seed][0][1]-trained[seed][0][0] for seed in shared])
        r_point = np.asarray([random[seed][0][1]-random[seed][0][0] for seed in shared])
        t_dist = np.asarray([trained[seed][1][1]-trained[seed][1][0] for seed in shared])
        r_dist = np.asarray([random[seed][1][1]-random[seed][1][0] for seed in shared])
        low, high = interval((t_dist-r_dist).mean(0))
        did.append({"layer": layer, "E": 8, "family": family, "metric": metric, "paired_seeds": len(shared),
                    "trained_delta": float(t_point.mean()), "random_delta": float(r_point.mean()), "difference_of_differences": float((t_point-r_point).mean()),
                    "CI_low": low, "CI_high": high, "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("학습 백본의 차이가 더 큼" if low > 0 else "무작위 백본의 차이가 더 큼")})
        if family == "ALL" and metric == "abs_r":
            overall.extend(zip(t_point, r_point, t_dist, r_dist))
    grand = []
    if overall:
        for index, label in ((0, "trained_v2_minus_A0"), (1, "random_v2_minus_A0"), (2, "trained_minus_random_delta")):
            point = np.mean([item[index] if index < 2 else item[0]-item[1] for item in overall])
            distribution = np.mean([item[index+2] if index < 2 else item[2]-item[3] for item in overall], axis=0)
            low, high = interval(distribution)
            grand.append({"comparison": label, "E": 8, "common_cells": len(overall), "difference": float(point), "CI_low": low, "CI_high": high,
                          "interpretation": "차이를 확인하지 못했다" if low <= 0 <= high else ("양의 차이" if low > 0 else "음의 차이")})
    return raw, averaged, did, grand


def make_report(root):
    if revised(root):
        from report_amended import main
        return main(root)
    artifacts = PROJECT / "HeartLang/reports/interpbench"
    artifacts.mkdir(parents=True, exist_ok=True)
    manifest, cells = collect(root)
    if cells:
        write_csv(artifacts / "sae_cells.csv", cells)
    registry = read_csv(root / "interpbench/configs/concepts.csv")
    concepts = [{"개념": row["concept_id"], "그룹": row["family"]} for row in registry if row["main"] == "yes"]
    outliers = [row for path in (root / "outliers").glob("*/layers.csv") for row in read_csv(path)]
    if outliers:
        write_csv(artifacts / "outlier_layers.csv", outliers)
    density = [row for path in (root / "dense").glob("*/layer_*/summary.csv") for row in read_csv(path)]
    dense_groups = {}
    for row in density:
        key = (row["model"], int(row["layer"]), row["method"], row["family"])
        dense_groups.setdefault(key, []).append(row)
    dense_summary = [{"model": key[0], "layer": key[1], "method": key[2], "family": key[3], "replicates": len(values),
                      "test_abs_r": float(np.mean([float(row["mean_test_abs_r"]) for row in values])),
                      "coverage": float(np.mean([float(row["coverage_020"]) for row in values]))} for key, values in sorted(dense_groups.items())]
    if dense_summary:
        write_csv(artifacts / "dense_summary.csv", dense_summary)
    paired_cells, paired_summary, did, grand = paired(root, manifest, cells) if cells else ([], [], [], [])
    if paired_cells:
        write_csv(artifacts / "paired_cells.csv", paired_cells)
        write_csv(artifacts / "paired_layer_family.csv", paired_summary)
    if did:
        write_csv(artifacts / "difference_of_differences.csv", did)
        write_csv(artifacts / "e8_learning_comparison.csv", grand)
    dense_differences = []
    for method in ("ridge", "native_coordinate", "random_dictionary"):
        def mean_for(model):
            values = [row["test_abs_r"] for row in dense_summary if row["model"] == model and row["method"] == method and row["family"] == "ALL"]
            return float(np.mean(values)) if len(values) == 5 else None
        trained = [mean_for(model) for model in ("heartlang_a0", "heartlang_v2own")]
        initializations = []
        for seed in (0, 1, 2):
            tail = f"_init{seed}" if seed else ""
            pair = [mean_for(model+tail) for model in ("heartlang_random_a0", "heartlang_random_v2own")]
            if all(value is not None for value in pair):
                initializations.append(pair[1]-pair[0])
        if all(value is not None for value in trained) and len(initializations) == 3:
            trained_delta = trained[1]-trained[0]
            dense_differences.append({"method": method, "trained_delta": trained_delta,
                                      "random_delta_mean": float(np.mean(initializations)), "random_delta_init_sd": float(np.std(initializations, ddof=1)),
                                      "difference_of_differences": trained_delta-float(np.mean(initializations)), "random_initializations": 3})
    if dense_differences:
        write_csv(artifacts / "dense_learning_comparison.csv", dense_differences)
    stability = [row for path in (root / "results").glob("audit_*/stability_layer_scale.csv") for row in read_csv(path)]
    for row in stability:
        group = [cell for cell in cells if cell["model"] == row["model"] and cell["layer"] == int(row["layer"]) and cell["E"] == int(float(row["expansion_E"]))]
        row["all_three_fidelity_pass"] = len(group) == 3 and all(cell["fidelity_pass"] for cell in group)
    if stability:
        write_csv(artifacts / "seed_stability.csv", stability)
    gate_path = root / "results/multiscale_sae/e8_gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else None
    stopped_at_gate = gate is not None and not gate["passed"]
    sanity = json.loads((root / "sanity/gate.json").read_text())
    if gate and not gate["passed"]:
        lead = f"공식 E=8 30셀 중 {gate['passed_cells']}셀만 충실도 기준을 통과하여 지시한 멈춤 조건에 따라 중단했다."
        lead += " 나머지 폭, 무작위 SAE, dense 기준선과 후속 bootstrap은 실행하지 않았다. 학습 대 무작위 접근성 및 사전학습 효과의 차이는 판단할 수 없다."
    elif len(cells) == 180 and len(dense_groups) == 720 and paired_summary:
        lead = "공식 SAE 180셀과 8개 표현의 dense 기준선을 완료했다. "
        for row in grand:
            label = {"trained_v2_minus_A0": "학습 백본 v2−A0", "random_v2_minus_A0": "무작위 백본 v2−A0", "trained_minus_random_delta": "두 차이의 차이"}[row["comparison"]]
            lead += f"E=8 공통 충실도 통과 셀의 {label}는 {row['difference']:+.4f} [95% CI {row['CI_low']:+.4f}, {row['CI_high']:+.4f}]이고 판정은 ‘{row['interpretation']}’다. "
        if not grand:
            lead += "E=8에서 네 모델이 모두 통과한 짝이 없어 SAE로 학습 효과와 입력 효과의 차이를 확인할 수 없다. "
        lead += "환자 표본 신뢰구간은 고정된 백본·SAE·선택 좌표에 대한 불확실성이며 사전학습 시드 변동을 포함하지 않는다. 입력 효과와 사전학습 효과의 인과 분리를 주장하지 않는다."
    else:
        lead = f"공식 분할과 정상 동작 검사를 통과해 진행 중이다. 현재 공식 SAE {len(cells)}/180셀, dense {len(dense_groups)}/720 모델·층·방법·그룹 조합이 완료됐다. 완료 전까지 학습 및 무작위 대조군의 접근성 차이나 사전학습 효과를 결론내리지 않는다."
    if (root / "continuation_failure.json").exists():
        lead = "실행 오류로 후속 작업을 중단했다. 상세 원인은 outputs/heartlang-interpbench/continuation_failure.json과 단계별 로그에 보존했다. 아래는 중단 시점의 완료 결과이며 전체 분석을 완료한 결과가 아니다.\n\n"+lead.replace("진행 중이다", "일부 완료했다")
    gate_groups = []
    if gate:
        for model in ("heartlang_a0", "heartlang_v2own"):
            for layer in (0, 3, 6, 8, 11):
                selected = [cell for cell in cells if cell["model"] == model and cell["layer"] == layer and cell["E"] == 8]
                if selected:
                    gate_groups.append({"model": model, "layer": layer, "passed": sum(cell["fidelity_pass"] for cell in selected),
                                        "cells": len(selected), "val_R2_mean": float(np.mean([cell["val_R2"] for cell in selected])),
                                        "val_dead_mean": float(np.mean([cell["val_dead"] for cell in selected]))})
        write_csv(artifacts / "e8_fidelity_summary.csv", gate_groups)
    paper = [
        {"모델": "CARDIAC-FM", "dense ridge": .764, "dense 1D": .377, "SAE 1D": .320, "random 1D": .232},
        {"모델": "CSFM", "dense ridge": .651, "dense 1D": .301, "SAE 1D": .266, "random 1D": .190},
        {"모델": "ECG-FM", "dense ridge": .766, "dense 1D": .385, "SAE 1D": .321, "random 1D": .243},
        {"모델": "ECG-JEPA", "dense ridge": .726, "dense 1D": .421, "SAE 1D": .342, "random 1D": .290},
        {"모델": "HuBERT-ECG", "dense ridge": .665, "dense 1D": .325, "SAE 1D": .265, "random 1D": .231},
        {"모델": "ST-MEM", "dense ridge": .725, "dense 1D": .379, "SAE 1D": .311, "random 1D": .245},
    ]
    source = root / "interpbench/paper/generated/paper_table_accessibility_calibration.tex"
    run_root = root / "report/runs" / str(time.time_ns())
    paths = [source, root / "preregistration.json", root / "sanity/gate.json"]
    paths += [Path(row["metrics"]) for row in manifest if Path(row["metrics"]).exists()]
    paths += list((root / "dense").glob("*/layer_*/complete.json"))
    write_json(run_root / "config.json", {**identity(), "wrapper_sha256": sha256(__file__),
               "input_sha256": {str(path): sha256(path) for path in paths},
               "completed_sae_cells": len(cells), "dense_summary_rows": len(dense_summary)})
    sections = ["# 공식 ECG-InterpBench 기반 HeartLang A0–v2 재평가", lead,
        "## 공식 코드, 사전 등록과 차이",
        "공식 저장소 [ECG-InterpBench](https://github.com/JayDuan123/2027-kdd-ECG-InterpBench)의 커밋 `de4e19d9ee8786eadef9d6530a01d585f933e8fc`를 수정 없이 사용했다. 새 코드는 `HeartLang/scripts/interpbench/`에만 두었고 HeartLang 모델·토크나이저는 변경하지 않았다. 결과 경로는 `outputs/heartlang-interpbench`다.",
        "사전 등록은 모델 결과 확인 전 커밋 `986d60a`, SHA-256 `491768c7943dae5fbb631cda23d22f70ee2e0f2273b73b2e0eae549b6b6704bd`에 고정했다. 커밋 전 진단 임시 저장 방식의 설명만 정리했고 분석 설정을 결과에 맞춰 바꾸지 않았다.",
        table([{"항목": "공식 분할·개념", "진입점": "benchmark_v1/build_manifest.py, configs/concepts.csv"},
               {"항목": "기록 평균 형식", "진입점": "scripts/build_probe_features.py"},
               {"항목": "사용자 모델 등록", "진입점": "discover_layer_specs(model_suffixes=...), build_manifest_rows_from_specs"},
               {"항목": "SAE", "진입점": "run_multiscale_sae_task.py, sae_reconciliation/batchtopk_sae.py"},
               {"항목": "환자 bootstrap", "진입점": "run_multiscale_sae_patient_bootstrap.py"},
               {"항목": "dense ridge·원 좌표", "진입점": "accessibility_calibration.py, run_accessibility_calibration_worker.py"},
               {"항목": "무작위 사전 20개", "진입점": "run_dictionary_accessibility_worker.py의 기본 seed 930000–930019와 원 encode_random_dictionary"},
               {"항목": "시드 재현성", "진입점": "audit_multiscale_sae.py, analyze_multiscale_sae_stability.py"}], ["항목", "진입점"]),
        "읽은 문서는 docs/multiscale_sae_benchmark.md, docs/protocol.md, docs/repository_guide.md, paper/sections/benchmark_design_multiscale.tex다. SAE 입력은 토큰 개별 상태가 아니라 기록 평균 float32 행렬이다. 12개 층을 저장하고 공식 깊이 매핑은 0/3/6/8/11로 확인한다.",
        "논문과 다른 점은 CLS 및 채널 ID 0을 제외하는 평균, PTB-XL 100 Hz 파형에 공식 train만으로 적합한 단일 scalar StandardScaler, 30/200 epoch 가중치, 무작위 백본 대조군 추가다. 무작위 초기화 0/1/2 각각에서 두 입력은 동일한 초기 가중치를 공유하며 SAE는 초기화 0만 사용한다. 패딩은 평균에서 빠지지만 attention에는 남는다.",
        "## 준비·정상 동작 검사",
        "NumPy 2.4.4에서 원 np.trapz 호출로 첫 공식 테스트가 중단됐다. 사용자가 NumPy 2.3.x 재검증을 승인한 뒤 전용 환경만 2.3.5로 고정했다. 동일 테스트 34개 중 30개 통과, 데이터 경로 조건의 4개 건너뜀, 오류 0개였다. 공식 코드와 기존 기본 환경은 유지했다. 최초 실패와 재개 영수증은 preparation/attempt_numpy24 및 attempt_numpy23에 별도 보존했다.",
        "공식 분할은 총 21,799건이며 train 15,149건/13,136명, val 3,325건/2,871명, test 3,325건/2,862명이다. 환자 중복 0명이고 49개 개념의 12SL·ECGDeli 원천 열을 모두 확인했다. 원 가중치 네 파일의 SHA-256도 재대조했다.",
        table([{"모델": row["model"], "super AUROC": row["macro_auroc"]} for row in sanity["results"]], ["모델", "super AUROC"]),
        "원 HeartLang superdiagnostic 선택 후 공식 train/test를 적용했다. 층 11 residual 평균을 train만으로 표준화하고 라벨별 L2 로지스틱 회귀(C=1, liblinear, max_iter=4000, tol=1e-6)를 적합하여 다섯 라벨 AUROC를 같은 비중으로 평균했다. v2가 A0보다 높아 정상 동작 검사를 통과했다. 기존 fold 분할 LP 재현 수치로 취급하지 않는다.",
        "검사 첫 호출은 두 atlas 완료 영수증 생성 전에 시작되어 지표 출력 전 중단했고, 완료 영수증·SHA-256 조건을 추가한 뒤 재실행했다. 무효 시도의 config는 preparation/sanity_aborted_before_atlas_completion에 남겼다. 초기 어댑터와 공식 코드의 행 해시 인코딩(쉼표/탭, 마지막 줄바꿈) 차이는 원 영수증을 유지한 채 records.csv를 공식 방식으로 재계산한 alignment.json으로 검증했다. 기록 순서와 값은 바꾸지 않았다.",
        "## 활성 이상치 진단",
        "train 2,000건을 seed 20260714로 고정 추출했다. 각 층·차원에서 비패딩 단어 상태의 절댓값 최대/중앙값을 구하고 100 초과를 표시했다. float32 원 상태와 정확한 중앙값을 사용했으며 첫 단어, 패딩 인접, 리드 ID, 시간 ID별 분모와 발생 수를 집계했다. 이는 서술적 진단이며 설정 변경에 쓰지 않는다. 상세 집계는 각 outliers/<모델>/positions.csv와 dimensions.csv에 보존한다.",
        table(outliers, ["model", "layer", "tokens", "flagged_dimensions", "flagged_tokens", "flagged_token_fraction"]),
        "## 공식 SAE 그리드",
        "E=1/4/8/16/32, k=96, seed 4311/4312/4313, 8,000스텝, 배치 256, Adam 3e-4 및 원 보조 손실·decoder 정규화를 사용한다. 판정은 val R²≥0.90 및 dead<0.20이다. 첫 학습 E=8 30셀 중 실패가 15셀 이상이면 이후 분석을 중단한다.",
        (f"E=8 판정: **{gate['passed_cells']}/30 통과**, 계속 진행={gate['passed']}." if gate else "E=8 판정은 아직 완료되지 않았다."),
        table(cells, ["model", "layer", "E", "seed", "val_R2", "val_dead", "val_L0", "fidelity_pass", "test_abs_r", "test_coverage"]),
        "각 test 접근성은 train 4,096건에서 개념별 절대 상관이 가장 큰 SAE 좌표를 고정한 뒤 계산한 |r|이다. coverage는 |r|≥0.20인 개념의 비율이며 49개를 같은 비중으로 평균한다. 충실도 실패 셀의 접근성은 진단용 원 출력이며 유효 비교에서 제외한다.",
        "### 환자 단위 차이와 개념 그룹",
        "차이는 v2−A0이며 양수는 v2의 접근성이 높다는 뜻이다. 공식 코드로 test 환자 2,862명을 2,000회, seed 20260714로 동일하게 다시 뽑았다. train 선택 좌표와 모델 가중치는 고정한다. 같은 층·폭·SAE seed의 두 셀이 모두 val 충실도를 통과한 경우만 비교하며, 같은 순서의 재표집 결과를 뺀다. 세 SAE seed는 고정 결과의 평균으로 묶고 다시 표집하지 않는다. 신뢰구간에 0이 포함되면 차이를 확인하지 못했다고 쓴다. paired_seeds는 실제 공통 통과 시드 수다.",
        table([row for row in paired_summary if row["metric"] == "abs_r"], ["comparison", "layer", "E", "family", "paired_seeds", "A0", "v2", "v2_minus_A0", "CI_low", "CI_high", "interpretation"]),
        "## Dense 기준선",
        "공식 fit_ridge_predictions(alpha=10), train 선택 원 좌표, 공식 ReLU/BatchTopK 무작위 사전 N=6144/k=96의 공통 20시드 대조군을 호출한다. Ridge는 전체 train으로 적합하고 단일 좌표는 동일한 4,096건 train으로 선택한다. 개념은 공식 train 평균 대치·표준화를 유지한다. 원 좌표와 무작위 대조군은 별도의 읽기 도구를 구현하지 않고 원 함수를 호출한다.",
        table(dense_summary, ["model", "layer", "method", "family", "replicates", "test_abs_r", "coverage"]),
        "Dense 표는 점 추정치이며 별도 환자 CI를 계산했다고 해석하지 않는다. 무작위 투영 20개의 평균과 백본 초기화 0/1/2의 변동은 서로 다른 반복이다. 개념 R² 평균은 주 지표로 사용하지 않는다.",
        "## 원 논문 6개 모델 참고값",
        "아래는 공식 커밋의 paper/generated/paper_table_accessibility_calibration.tex에서 인용한 E=8·다섯 깊이 평균 test |r|이다. **이 서버에서 재실행한 값이 아니다.** 같은 지표 축의 참고이며 모델 순위의 직접 재현을 주장하지 않는다.",
        table(paper, ["모델", "dense ridge", "dense 1D", "SAE 1D", "random 1D"]),
        "## NAS 보관·한계",
        "이전 표현 48개 파일, 48.14 GiB를 /path/to/nas/ecg-tokenizer/archive/heartlang-interpretability/representations로 옮겼다. 원 추출 해시, 복사 중 해시, NAS 전 파일 재읽기 해시를 모두 대조한 뒤 기존 경로를 symlink로 유지했다. 가중치·원 파형·기존 SAE는 보존했고 docs/storage-paths.json에 이동 관계를 기록했다. storage/complete.json과 inventory.csv가 검증 영수증이다.",
        "각 변형에 사전학습 백본이 하나여서 사전학습 시드 변동을 구분할 수 없다. 30/200 epoch 결과이며 검출기·기준선 처리·분할·VQ teacher 등 앞단 구성요소가 함께 바뀌어 개별 원인의 효과로 해석할 수 없다. 12SL/ECGDeli는 자동 측정값이다. 패딩이 attention에 남고 풀링은 비패딩 평균이다. 공식 환자 분할은 과거 strat_fold와 다르며 이미 본 시험 기록을 새 미사용 확증셋으로 표현하지 않는다. SAE 충실도에 따른 비교 제외와 공통 통과 셀 수를 함께 확인해야 한다.",
    ]
    position = sections.index("## Dense 기준선")
    sections[position:position] = [
        "### 학습 백본과 무작위 백본의 차이 비교",
        "E=8에서 네 모델이 모두 충실도를 통과한 동일 층·seed만 사용한다. 아래 두 차이의 차이는 (학습 v2−학습 A0)−(무작위 v2−무작위 A0)다. 두 백본 차이에 동일 환자 재표집이 적용되어 환자 수준의 짝이 유지된다. 사전학습 백본이 변형당 하나이므로 인과 효과의 분리나 사전학습 시드에 대한 일반화를 뜻하지 않는다.",
        table(grand, ["comparison", "common_cells", "difference", "CI_low", "CI_high", "interpretation"]),
        table([row for row in did if row["metric"] == "abs_r"], ["layer", "family", "paired_seeds", "trained_delta", "random_delta", "difference_of_differences", "CI_low", "CI_high", "interpretation"]),
        "### SAE 시드 재현성",
        "공식 코드로 활성 빈도 상위 256개 non-dead decoder 방향을 signed cosine Hungarian matching으로 연결하고 무작위 100회 pairing의 평균과 비교했다. 상위 방향 개수가 256 미만이면 세 시드에 공통으로 가능한 개수를 사용한다. 원 공식 행렬 감사는 학습 모델 150셀과 무작위 모델 30셀의 완전 요인 조합을 별도로 검증한다. 세 시드 모두 충실도를 통과한 그룹만 유효 재현성 비교로 해석하고 나머지는 진단용으로 표시한다.",
        table(stability, ["model", "layer", "expansion_E", "seed_pairs", "all_three_fidelity_pass", "matched_cosine_mean", "stability_above_random_mean", "subspace_overlap_mean"]),
    ]
    position = sections.index("## 활성 이상치 진단")
    sections[position:position] = ["## 공식 개념 목록", "공식 configs/concepts.csv에서 main=yes인 49개를 그대로 사용한다. 결측률을 보고 개념을 추가·제외하지 않으며 train 통계로 대치한다. 모든 개념이 같은 비중을 갖고 다음 다섯 그룹으로 분류된다.", table(concepts, ["개념", "그룹"])]
    if gate:
        position = sections.index("## 공식 SAE 그리드")+1
        note = ""
        if stopped_at_gate:
            note = ("**중단 사유는 재구성 R² 부족이 아니라 dead 비율이다.** 30셀 모두 val R²≥0.90이지만 21셀에서 dead≥0.20이었다. "
                    "A0는 0/15셀, v2는 층 6·8·11의 9/15셀이 통과했다. "
                    "dead는 VQ 코드가 아니라 SAE의 6,144개 좌표 중 val 기록 3,325건에서 한 번도 활성화되지 않은 좌표의 비율이다. "
                    "재구성은 잘되더라도 이 사전 등록 기준에는 미달할 수 있다. "
                    "두 모델이 함께 통과한 짝이 없어 유효한 SAE 접근성 차이의 비교와 환자 CI는 없다. "
                    "이 결과만으로 임상 정보가 사라졌다거나 v2의 접근성이 향상됐다고 결론내리지 않는다.")
        sections[position:position] = [note, table(gate_groups, ["model", "layer", "passed", "cells", "val_R2_mean", "val_dead_mean"])]
    if stopped_at_gate:
        heading = sections.index("### 환자 단위 차이와 개념 그룹")
        sections[heading+1] = "멈춤 조건에 따라 환자 bootstrap과 접근성 차이 CI 계산을 실행하지 않았다. 계획은 동일 test 환자 2,862명을 공식 seed 20260714로 2,000회 재표집하여 공통 충실도 통과 셀만 비교하는 것이었다. A0의 모든 셀이 실패하여 공통 통과 짝은 0개다."
        heading = sections.index("### SAE 시드 재현성")
        sections[heading+1] = "멈춤 조건에 따라 decoder Hungarian matching과 100회 무작위 pairing 대조군은 실행하지 않았다. 위 표의 세 SAE 학습 시드 반복 완료와 decoder 재현성 분석 완료는 구분한다."
        heading = sections.index("### 학습 백본과 무작위 백본의 차이 비교")
        sections[heading+1] = "무작위 SAE와 환자 bootstrap을 실행하지 않아 두 차이의 차이는 계산하지 않았다. 계획은 E=8에서 네 모델이 모두 충실도를 통과한 동일 층·seed에 대해 (학습 v2−학습 A0)−(무작위 v2−무작위 A0)를 동일 환자 재표집으로 비교하는 것이었다."
        heading = sections.index("## Dense 기준선")
        sections[heading+1] = "멈춤 조건에 따라 dense ridge, 원 좌표 및 무작위 사전 20시드 기준선을 실행하지 않았다. 백본 초기화 0의 두 표현은 이미 추출했지만 초기화 1/2 반복과 dense 평가는 진행하지 않았다. 따라서 학습 백본의 차이와 무작위 백본의 차이를 구분하는 결론은 아직 없다."
    position = sections.index("## 원 논문 6개 모델 참고값")
    sections[position:position] = ["### Dense 초기화 변동과 두 차이 비교",
        "먼저 각 모델의 다섯 층을 같은 비중으로 평균하고, 무작위 투영 대조군은 20개 투영 시드를 먼저 평균한다. 무작위 백본의 v2−A0 차이를 공유 초기화 0/1/2별로 구한 뒤 그 세 차이의 평균과 표본 표준편차를 표시한다. 아래 표의 표준편차는 초기화 변동이며 환자 재표집 신뢰구간이 아니다. 두 차이의 차이는 점 추정치로만 기술한다.",
        table(dense_differences, ["method", "trained_delta", "random_delta_mean", "random_delta_init_sd", "difference_of_differences", "random_initializations"])]
    if stopped_at_gate:
        heading = sections.index("### Dense 초기화 변동과 두 차이 비교")
        sections[heading+1] = "초기화 1/2의 표현과 dense 기준선을 실행하지 않아 초기화 변동 및 dense 두 차이의 차이도 계산하지 않았다."
    if cells:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        output = root / "report"
        output.mkdir(exist_ok=True)
        models = list(dict.fromkeys(cell["model"] for cell in cells))
        figure, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4), squeeze=False)
        for axis, model in zip(axes[0], models):
            expansions = sorted({cell["E"] for cell in cells if cell["model"] == model})
            values = np.full((5, len(expansions)), np.nan)
            for i, layer in enumerate((0, 3, 6, 8, 11)):
                for j, expansion in enumerate(expansions):
                    selected = [cell["val_R2"] for cell in cells if cell["model"] == model and cell["layer"] == layer and cell["E"] == expansion]
                    if selected:
                        values[i, j] = np.mean(selected)
            picture = axis.imshow(values, vmin=0, vmax=1, aspect="auto")
            axis.set(xticks=range(len(expansions)), xticklabels=expansions, yticks=range(5), yticklabels=[0, 3, 6, 8, 11], xlabel="Expansion E", ylabel="Layer", title=model)
            figure.colorbar(picture, ax=axis, label="Validation reconstruction R2")
        figure.tight_layout()
        figure.savefig(output / "fidelity.png", dpi=180)
        plt.close(figure)
        sections.insert(sections.index("### 환자 단위 차이와 개념 그룹"), f"![층·폭별 시드 평균 충실도]({report_image(root, 'fidelity.png')})")
    destination = PROJECT / "HeartLang/reports/interpbench_a0_vs_v2.md"
    destination.write_text("\n\n".join(sections)+"\n")
    write_json(run_root / "complete.json", {"config_sha256": sha256(run_root / "config.json"), "report_sha256": sha256(destination),
               "aggregate_csv_sha256": {path.name: sha256(path) for path in artifacts.glob("*.csv")}})
    print(f"한국어 보고서 갱신: SAE {len(cells)}/180셀, {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    make_report(parser.parse_args().root.resolve())
