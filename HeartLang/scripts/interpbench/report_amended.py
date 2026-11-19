"""Report all-cell metrics under the appended protocol correction."""
import json
from pathlib import Path
import time

import numpy as np

from common import PROJECT, identity, sha256, write_json
from grid import read_csv, write_csv
from policy import active_manifest, amendment


def main(root):
    from report import collect, table
    entry = amendment(root)
    manifest, cells = collect(root)
    artifact = PROJECT / "HeartLang/reports/interpbench"
    artifact.mkdir(exist_ok=True)
    write_csv(artifact / "sae_cells.csv", cells)
    surface = []
    for model in entry["models"]:
        for layer in entry["layers"]:
            for expansion in entry["expansions"]:
                selected = [cell for cell in cells if (cell["model"], cell["layer"], cell["E"]) == (model, layer, expansion)]
                if selected:
                    surface.append({"model": model, "layer": layer, "E": expansion, "seeds": len(selected),
                                    **{key: float(np.mean([cell[source] for cell in selected])) for key, source in
                                       (("val_R2", "val_R2"), ("val_dead", "val_dead"), ("val_L0", "val_L0"), ("fidelity_pass_fraction", "fidelity_pass"), ("test_abs_r", "test_abs_r"), ("coverage", "test_coverage"))}})
    if surface:
        write_csv(artifact / "all_cells_surface.csv", surface)
    dense = [row for path in (root / "dense").glob("*/layer_*/summary.csv") for row in read_csv(path)]
    groups = {}
    for row in dense:
        groups.setdefault((row["model"], row["layer"], row["method"], row["family"]), []).append(row)
    dense_rows = [{"model": key[0], "layer": key[1], "method": key[2], "family": key[3], "replicates": len(values),
                   "test_abs_r": float(np.mean([float(row["mean_test_abs_r"]) for row in values])),
                   "coverage": float(np.mean([float(row["coverage_020"]) for row in values]))} for key, values in sorted(groups.items())]
    if dense_rows:
        write_csv(artifact / "dense_summary.csv", dense_rows)
    dense_points = []
    if len(list((root / "dense").glob("*/layer_*/complete.json"))) == 40:
        for method in ("ridge", "native_coordinate", "random_dictionary"):
            def point(model):
                selected = [row["test_abs_r"] for row in dense_rows if row["model"] == model and row["method"] == method and row["family"] == "ALL"]
                if len(selected) != 5:
                    raise ValueError("A completed dense model must contain all five depths")
                return float(np.mean(selected))
            trained = [point(model) for model in ("heartlang_a0", "heartlang_v2own")]
            random = np.asarray([[point(model+(f"_init{seed}" if seed else "")) for model in ("heartlang_random_a0", "heartlang_random_v2own")] for seed in (0, 1, 2)])
            delta = random[:, 1]-random[:, 0]
            dense_points.append({"method": method, "trained_A0": trained[0], "trained_v2": trained[1], "trained_delta": trained[1]-trained[0],
                                 "random_A0_mean": float(random[:, 0].mean()), "random_v2_mean": float(random[:, 1].mean()),
                                 "random_delta_mean": float(delta.mean()), "random_delta_init_sd": float(delta.std(ddof=1)),
                                 "difference_of_differences": trained[1]-trained[0]-float(delta.mean())})
        write_csv(artifact / "completed_dense_comparison.csv", dense_points)
    outliers = [row for path in (root / "outliers").glob("*/layers.csv") for row in read_csv(path)]
    concepts = [{"concept": row["concept_id"], "family": row["family"]} for row in read_csv(root / "interpbench/configs/concepts.csv") if row["main"] == "yes"]
    summary = root / "results/all_cells_summary"
    profiles = read_csv(summary / "model_auc.csv") if (summary / "model_auc.csv").exists() else []
    contrasts = read_csv(summary / "model_contrasts.csv") if (summary / "model_contrasts.csv").exists() else []
    family = read_csv(summary / "family_contrasts.csv") if (summary / "family_contrasts.csv").exists() else []
    dense_comparison = read_csv(summary / "dense_learning_comparison.csv") if (summary / "dense_learning_comparison.csv").exists() else []
    fidelity = read_csv(summary / "fidelity_fractions.csv") if (summary / "fidelity_fractions.csv").exists() else []
    stability_auc = read_csv(summary / "stability_auc.csv") if (summary / "stability_auc.csv").exists() else []
    stability = [row for path in (root / "results").glob("audit_*/stability_layer_scale.csv") for row in read_csv(path)]
    for name in ("model_auc.csv", "model_contrasts.csv", "family_contrasts.csv", "layer_family_contrasts.csv", "layer_auc.csv", "matched_scale.csv", "fidelity_fractions.csv", "dense_learning_comparison.csv", "stability_auc.csv"):
        if (summary / name).exists():
            (artifact / name).write_bytes((summary / name).read_bytes())
    if stability:
        write_csv(artifact / "seed_stability.csv", stability)
    progress = json.loads((root / "progress.json").read_text())
    guard_path = root / "amendment1/reconstruction_guard.json"
    guard = json.loads(guard_path.read_text()) if guard_path.exists() else None
    complete = len(cells) == 300 and len(list((root / "dense").glob("*/layer_*/complete.json"))) == 40 and (summary / "complete.json").exists()
    introduction = ("300셀 전체와 dense 기준선의 분석을 완료했다." if complete else
                    f"변경한 지시에 따라 재개했다. 현재 SAE {len(cells)}/300셀, dense {len(list((root / 'dense').glob('*/layer_*/complete.json')))}/40개 모델·층 조합이 완료됐다.")
    main_comparisons = [row for row in contrasts if row.get("metric") == "semantic_alignment" and row.get("comparison") in ("trained_v2_minus_A0", "random_v2_minus_A0", "difference_of_differences")]
    if complete:
        introduction += " 접근성은 49개 개념의 평균 test |r|를 다섯 SAE 폭에 걸쳐 적분한 AUC다."
        labels = {"trained_v2_minus_A0": "학습 백본의 v2−A0", "random_v2_minus_A0": "무작위 백본의 v2−A0", "difference_of_differences": "두 차이의 차이(학습−무작위)"}
        for row in main_comparisons:
            introduction += f" {labels[row['comparison']]}는 {float(row['difference']):+.4f} [95% CI {float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}]이다."
        introduction += " 이번 고정 체크포인트에서는 v2의 이점이 사전학습 없이도 나타났고 무작위 백본에서 그 차이가 더 컸다. 사전학습이 임상 측정값 접근성의 v2 이점을 더 키웠다는 해석은 지지하지 않는다."
    else:
        introduction += " 최종 접근성 비교와 사전학습 효과의 차이는 전체 다섯 폭이 완성된 뒤 판단한다."
    if progress["status"] == "stopped":
        introduction = "현재 실행이 중단돼 있다. progress.json과 amendment1/failure.json 또는 reconstruction_guard.json을 확인해야 한다. "+introduction
    sections = ["# 공식 ECG-InterpBench 기반 HeartLang A0–v2 재평가", introduction,
        "## 사전 등록 변경 이력",
        "최초 사전 등록은 커밋 986d60a, SHA-256 491768c7943dae5fbb631cda23d22f70ee2e0f2273b73b2e0eae549b6b6704bd에 고정했다. 최초 문서의 모든 항목을 유지하고 원본 바이트를 preregistration_history/original.json에 보관했다.",
        "사용자가 공식 논문 benchmark_design_multiscale.tex의 측정 충실도·공통 폭 요약 및 docs/multiscale_sae_benchmark.md를 근거로 변경을 지시했다. 커밋 **b9acd13**에서 preregistration.json의 amendments에 이력과 이유를 추가한 뒤 재개했다. 이 변경은 기존 학습 E=8 30셀 결과를 본 후 이루어졌음을 명시한다. 당시 30셀 모두 R²≥0.90, 9셀만 R²·dead 결합 기준을 통과했다. 변경 전에 나머지 폭, 무작위 SAE, dense 지표와 bootstrap은 보지 않았다.",
        "폐기한 규칙은 E=8 결합 충실도 과반 실패 시 중단과 공통 충실도 통과 셀만 비교하는 것이다. 현재는 **300셀 모두**의 bootstrap·접근성·coverage·시드 재현성·다섯 폭 AUC를 계산한다. R²≥0.90 및 dead<0.20의 통과 비율은 별도 보고 지표이며 셀을 제외하지 않는다. 사용자가 무작위 백본도 모든 폭을 실행하도록 추가 승인했다.",
        "현재 측정 도구 중단 조건은 **val R²<0.90이 엄격한 과반**인 경우뿐이다. 최초 고정 점검은 기존 E=8 30셀 중 16셀 이상이고, 전체 계획은 300셀 중 151셀 이상이다. 불완전한 실행 초반의 비율을 전체 비율로 오인하지 않는다. dead 비율은 중단 조건이 아니며 dense는 SAE와 독립적으로 진행한다. 자원 부족과 실행 오류는 별도로 기록한다.",
        "## 공식 코드와 실험 설정",
        "공식 커밋 de4e19d9ee8786eadef9d6530a01d585f933e8fc를 수정 없이 호출한다. HeartLang 모델·토크나이저도 바꾸지 않았다. 원 build_manifest와 configs/concepts.csv, 기록 평균 형식 build_probe_features.py, discover_layer_specs 및 build_manifest_rows_from_specs, run_multiscale_sae_task.py, run_multiscale_sae_patient_bootstrap.py, audit_multiscale_sae.py, analyze_multiscale_sae_stability.py를 사용한다. Dense는 accessibility_calibration.py와 run_accessibility_calibration_worker.py의 원 함수를 호출한다.",
        "논문의 450셀은 6개 모델의 격자다. 이번 격자는 학습 A0/v2와 공유 초기화 0 무작위 A0/v2의 4개 모델 × 5층 × 5폭 × 3시드 = 300셀이다. 기존 30셀의 가중치와 지표는 해시 검증 후 재사용하고 원 180셀 manifest·중단 영수증은 남긴다. 현재 manifest는 training_manifest_amendment1.csv다.",
        "층은 0/3/6/8/11, E=1/4/8/16/32, N=768/3072/6144/12288/24576, k=96, seed=4311/4312/4313, 8000스텝, 배치 256, Adam 3e-4다. 원 보조 손실·decoder 제약·평가 배치를 유지한다. SAE 입력은 층별 float32 기록 평균이다.",
        "원 논문 대비 차이는 CLS·채널 0 패딩 제외 평균, 공식 train에만 적합한 PTB-XL 100 Hz 단일 scalar StandardScaler, 30/200 epoch 백본, 무작위 초기화 대조군 추가다. 패딩은 attention에 남는다. 자동 측정 49개 개념을 같은 비중으로 평균하며 결측은 원 train 평균 대치 프로토콜을 유지한다.",
        "## 0–1단계와 정상 동작 확인",
        "공식 데이터는 21,799건, train/val/test 15,149/3,325/3,325건이며 환자 중복은 0명이다. 공식 49개 개념 원천 열을 모두 확인했다. NumPy 2.4.4의 np.trapz 오류 후 사용자 승인으로 전용 환경을 2.3.5로 고정했다. 공식 단위 테스트는 30개 통과, 로컬 데이터 조건 4개 건너뜀, 오류 0개다. 원 공식 코드는 그대로다.",
        "PTB-XL super의 공식 train→test 정상 동작 검사 AUROC는 A0 0.900186, v2 0.917535로 통과했다. 층 11 residual 평균에 train만으로 표준화한 라벨별 L2 로지스틱 회귀를 적용한 연결 확인용 값이다. 기존 fold 분할 LP 재현 수치로 취급하지 않는다.",
        "## 개념과 활성 이상치 진단", table(concepts, ["concept", "family"]),
        "기존에 고정한 train 2,000건의 float32 토큰에서 차원별 최대 절댓값/정확한 중앙값 비율 >100을 집계했다. 첫 단어, 패딩 인접, 리드·시간 ID 위치별 집계는 outliers/<모델>/positions.csv에 있다. 진단 결과에 맞춰 학습 설정을 바꾸지 않았다.",
        table(outliers, ["model", "layer", "tokens", "flagged_dimensions", "flagged_tokens", "flagged_token_fraction"]),
        "## 전 셀 충실도·접근성·coverage",
        ("아래는 300셀 전체의 층·폭별 세 시드 평균이다." if complete else "아래는 완료한 셀만의 중간 표이며 각 행에서 세 시드가 모두 완료됐는지 확인한다.")+" **충실도 미달 셀도 포함한다.** dead는 SAE 좌표 중 val에서 한 번도 활성화되지 않은 비율이며 VQ 코드 사용률과 다르다.",
        table(surface, ["model", "layer", "E", "seeds", "val_R2", "val_dead", "val_L0", "fidelity_pass_fraction", "test_abs_r", "coverage"]),
        "공식 audit_multiscale_sae.py의 모델 통과 비율은 세 시드의 R²와 dead를 먼저 평균한 뒤 층·폭 25개 그룹에 결합 기준을 적용한다. 모델 표의 fidelity_pass_fraction은 이 정의를 따른다. 추가로 개별 시드 75셀의 통과 비율도 per_seed_cell_pass_fraction으로 구분해 남긴다. 층·폭 표의 비율은 해당 세 개별 시드의 통과 비율이다. 어느 정의도 셀 제외에 사용하지 않는다.",
        table(fidelity, ["model", "cells", "layer_scale_groups", "fidelity_pass_fraction", "per_seed_cell_pass_fraction", "R2_below_090_fraction", "mean_dead_fraction", "mean_L0"]),
        "![모든 셀의 재구성·dead·충실도 통과 비율](../../outputs/heartlang-interpbench/report/all_cells_fidelity.png)",
        "## 모든 셀의 환자 bootstrap과 다섯 폭 AUC",
        "환자 2,862명에서 2,000회, 공통 seed 20260714로 재표집한다. BatchTopK는 고정 원 test 배치 256에서 한 번 계산하고 환자별 충분통계에 가중치를 적용한다. 모든 셀에서 환자 집합·군집 크기·재표집 설계 해시가 같아야 한다. R²의 SST 기준 평균도 고정한다. 세 SAE 시드는 매 재표집 안에서 평균하며 재표집하지 않는다.",
        "공식 log_auc 함수로 log(E)의 다섯 점 사다리꼴 면적을 log32−log1로 나누고 같은 다섯 층과 세 시드를 평균한다. 모델별 최적 폭 선택은 하지 않는다. 네 모델의 동일 환자 AUC를 빼서 비교하고, 학습 v2−A0와 무작위 v2−A0 및 두 차이의 차이를 보고한다. 95% CI가 0을 포함하면 차이를 확인하지 못했다고 쓴다.",
        table(profiles, ["model", "metric", "auc", "ci_low", "ci_high", "cells"]),
        table(contrasts, ["comparison", "metric", "difference", "ci_low", "ci_high", "q_bh", "interpretation"]),
        table(family, ["comparison", "family", "metric", "difference", "ci_low", "ci_high", "interpretation"]),
        "## 공식 시드 재현성",
        "모든 층·폭에서 활성 빈도 상위 최대 256개 non-dead decoder 방향을 signed cosine Hungarian matching으로 연결하고 100회 무작위 pairing 기준선과 비교한다. 충실도 미달 셀도 포함하며 공식 selected-subspace overlap과 다섯 폭 안정성 AUC를 함께 보고한다.",
        table(stability, ["model", "layer", "expansion_E", "matched_cosine_mean", "stability_above_random_mean", "subspace_overlap_mean"]),
        table(stability_auc, ["model", "multiscale_stability_auc", "multiscale_subspace_auc", "n_layer_scale_cells"]),
        "## 독립 dense 기준선",
        "고정 alpha=10 ridge, train 4096건에서 선택한 원 좌표, 공통 무작위 사전 20시드(930000–930019)를 원 공식 함수로 계산한다. Ridge는 전체 train으로 적합한다. 무작위 백본 초기화는 0/1/2이며 각 초기화마다 A0와 v2가 같은 가중치를 공유한다. SAE 통과 여부와 무관하게 바로 진행한다.",
        "완료된 dense의 요약은 다섯 층과 49개 개념을 같은 비중으로 평균한 test |r|다. 무작위 사전은 각 층에서 20개 투영 시드를 먼저 평균하고, 무작위 백본은 공유 초기화 세 개에서 A0와 v2를 짝지어 차이를 구한다. 아래는 고정 시험 자료의 점 추정치이며 환자 신뢰구간은 계산하지 않았다.",
        table(dense_points, ["method", "trained_A0", "trained_v2", "trained_delta", "random_A0_mean", "random_v2_mean", "random_delta_mean", "random_delta_init_sd", "difference_of_differences"]),
        ("완료된 dense 점 추정에서는 세 기준선 모두 학습 및 무작위 백본에서 v2−A0가 양수다. 세 기준선 모두 무작위 백본의 차이가 학습 백본의 차이보다 커서 두 차이의 차이는 음수다. v2의 이점이 입력 차이만으로도 나타나는 양상이며, 사전학습이 이점을 더 키웠다는 결론을 지지하는 점 추정은 아니다. Dense 표에는 환자 CI가 없으므로 이 표만으로 통계적으로 차이를 확인했다고 해석하지 않는다. 위의 환자 CI가 있는 SAE 결과와 구분한다." if dense_points else "dense 기준선은 아직 전체 조합이 완료되지 않았다."),
        table(dense_rows, ["model", "layer", "method", "family", "replicates", "test_abs_r", "coverage"]),
        table(dense_comparison, ["method", "trained_delta", "random_delta_mean", "random_delta_init_sd", "difference_of_differences"]),
        "Dense 초기화 표준편차는 세 무작위 초기화의 변동이며 환자 CI가 아니다. 무작위 투영 20개는 이와 다른 반복이다. R²의 개념 평균은 주 지표로 사용하지 않는다.",
        "## 원 논문 참고와 한계",
        "원 논문 E=8·다섯 깊이 평균의 dense ridge/SAE 1D |r|는 CARDIAC-FM 0.764/0.320, CSFM 0.651/0.266, ECG-FM 0.766/0.321, ECG-JEPA 0.726/0.342, HuBERT-ECG 0.665/0.265, ST-MEM 0.725/0.311이다. 출처는 공식 paper/generated/paper_table_accessibility_calibration.tex이며 이 서버에서 재실행한 값이 아니다. E=8 참고값과 다섯 폭 AUC는 다른 집계이므로 서로 직접 빼지 않는다.",
        "사전학습 백본은 변형마다 하나라 사전학습 시드 변동을 분리하지 못한다. 30/200 epoch 가중치이며 검출기·기준선·분할·VQ teacher 등 앞단 구성요소가 함께 바뀌었다. 자동 12SL/ECGDeli 측정값과 비패딩 평균을 사용하고 attention에는 패딩이 남는다. 환자 CI는 고정된 백본·SAE·train 선택 좌표에서 환자 표본 불확실성만 나타낸다. 이전에 본 test를 새로운 미사용 확증셋으로 표현하지 않는다.",
        "이전 표현 48.14 GiB, 48파일은 NAS에 전 파일 SHA-256 재검증 후 보관했고 기존 경로를 symlink로 보존했다. 원 가중치와 파형, SAE 결과는 지우지 않았다. 이전 중단은 당시 지시한 규칙에 따른 이력으로 보존하고 현재의 유효하지 않은 셀 제외 규칙으로 다시 적용하지 않는다.",
    ]
    if complete:
        clinical_rows = []
        for name in ("RATE_RHYTHM", "INTERVAL", "AXIS", "AMPLITUDE", "ST_T"):
            selected = {row["comparison"]: row for row in family if row["family"] == name and row["metric"] == "semantic_alignment"}
            trained, random, interaction = (selected[key] for key in ("trained_v2_minus_A0", "random_v2_minus_A0", "difference_of_differences"))
            clinical_rows.append({"family": name, "trained_delta": float(trained["difference"]), "trained_CI_low": float(trained["ci_low"]), "trained_CI_high": float(trained["ci_high"]),
                                  "random_delta": float(random["difference"]), "difference_of_differences": float(interaction["difference"]),
                                  "interaction_CI_low": float(interaction["ci_low"]), "interaction_CI_high": float(interaction["ci_high"]), "interpretation": interaction["interpretation"]})
        write_csv(artifact / "clinical_group_summary.csv", clinical_rows)
        layer_data = read_csv(summary / "layer_family_contrasts.csv")
        layer_comparison = []
        for layer in entry["layers"]:
            selected = {row["comparison"]: row for row in layer_data if row["family"] == "ALL" and row["metric"] == "semantic_alignment" and int(row["layer"]) == layer}
            trained, interaction = selected["trained_v2_minus_A0"], selected["difference_of_differences"]
            layer_comparison.append({"layer": layer, "trained_delta": float(trained["difference"]), "CI_low": float(trained["ci_low"]), "CI_high": float(trained["ci_high"]),
                                     "difference_of_differences": float(interaction["difference"]), "interaction_CI_low": float(interaction["ci_low"]), "interaction_CI_high": float(interaction["ci_high"]), "interpretation": interaction["interpretation"]})
        write_csv(artifact / "layer_comparison_summary.csv", layer_comparison)
        sections[2:2] = ["## 주요 결과 해석",
            "학습 백본에서 v2−A0 접근성 차이는 다섯 개념 그룹과 다섯 층에서 모두 양수이고 각 환자 CI는 0을 포함하지 않는다. 가장 큰 그룹 차이는 리듬·타이밍(RATE_RHYTHM, +0.1683), 가장 큰 층 차이는 층 0(+0.0908)이었다. 이는 사전에 지정한 그룹·층의 기술적 비교이며 결과를 보고 모델별 최적 폭을 선택한 것이 아니다.",
            table(clinical_rows, ["family", "trained_delta", "trained_CI_low", "trained_CI_high", "random_delta", "difference_of_differences", "interaction_CI_low", "interaction_CI_high", "interpretation"]),
            "학습−무작위의 두 차이의 차이는 리듬·타이밍, 축, 진폭, ST/T 그룹에서 음수였다. 간격(INTERVAL) 그룹에서는 이 차이의 CI가 0을 포함해 차이를 확인하지 못했다. 층 0에서도 두 차이의 차이를 확인하지 못했고, 층 3·6·8·11에서는 무작위 백본의 v2 이점이 더 컸다.",
            table(layer_comparison, ["layer", "trained_delta", "CI_low", "CI_high", "difference_of_differences", "interaction_CI_low", "interaction_CI_high", "interpretation"]),
            "사전학습 전체가 무효라는 뜻은 아니다. A0는 학습−무작위의 접근성 AUC가 +0.0301 [0.0262, 0.0341]로 높았다. v2의 평균 접근성은 학습−무작위 −0.0023 [−0.0056, 0.0015]로 차이를 확인하지 못했지만 coverage AUC는 학습 쪽이 +0.0388 [0.0211, 0.0467] 높았다. Dense ridge 점 추정도 양쪽 모두 학습 백본이 높다. 이 작업은 자동 임상 측정값을 표현에서 꺼내기 쉬운 정도를 측정하며 진단 성능이나 사전학습 일반 효과를 대체하지 않는다."
        ]
    from plots_amended import make_plots
    make_plots(root, surface)
    if (root / "report/clinical_accessibility_auc.png").exists():
        position = sections.index("## 공식 시드 재현성")
        sections.insert(position, "![층·개념 그룹별 다섯 폭 접근성 AUC 차이와 95% 환자 CI](../../outputs/heartlang-interpbench/report/clinical_accessibility_auc.png)")
    destination = PROJECT / "HeartLang/reports/interpbench_a0_vs_v2.md"
    destination.write_text("\n\n".join(sections)+"\n")
    receipt = root / "report/runs" / str(time.time_ns())
    paths = [root / "preregistration.json", active_manifest(root)]
    paths += [Path(row["metrics"]) for row in manifest if Path(row["metrics"]).exists()]
    paths += list((root / "dense").glob("*/layer_*/complete.json")) + list((root / "dense").glob("*/layer_*/summary.csv"))
    paths += list(summary.glob("*.csv")) + list((root / "outliers").glob("*/layers.csv"))
    write_json(receipt / "config.json", {**identity(), "script_sha256": sha256(__file__), "input_sha256": {str(path): sha256(path) for path in paths}, "include_all_cells": True})
    write_json(receipt / "complete.json", {"report_sha256": sha256(destination), "completed_sae_cells": len(cells), "progress": progress})
    print(f"변경 지시 보고서 갱신: SAE {len(cells)}/300셀, 충실도 제외 없음", flush=True)
