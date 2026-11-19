# HeartLang A0–v2 공식 ECG-InterpBench 비교

최종 결과는 [공식 재평가 보고서](../../reports/interpbench_a0_vs_v2.md)에 있다. 300개 SAE 셀, 셀마다 환자 bootstrap 2,000회, 다섯 폭 AUC, 시드 재현성, dense와 무작위 초기화 대조군까지 완료한 실행이다.

## 이 브랜치의 범위

`ECG-Interp`는 `jung2`의 HeartLang 구현 위에 추가한 해석실험 코드·보고서·집계·사전등록 이력을 담는다. 실제 실행 커밋과 사전등록 변경 커밋을 추적할 수 있도록 원래 커밋 이력을 유지했다. 원 HeartLang 모델·토크나이저 코드와 공식 InterpBench 소스는 수정하지 않았다.

- `HeartLang/scripts/interpbench/`: 공식 재평가의 어댑터와 실행·집계 래퍼.
- `HeartLang/reports/interpbench_a0_vs_v2.md`, `HeartLang/reports/interpbench/`: 현재 결과와 작은 집계 CSV.
- `outputs/heartlang-interpbench/preregistration.json`: 최초 항목과 승인된 변경 이력.
- `outputs/heartlang-interpbench/preregistration_history/original.json`: 최초 사전등록 원본.
- `HeartLang/scripts/interp/`, `HeartLang/reports/interp_a0_vs_v2*`: 이전 755개 개념·토큰 SAE 실험의 코드와 기록. 현재 공식 재평가 수치와 합치지 않는다. 새 어댑터는 이 디렉토리의 기존 `model_io.py`, `weights.py`, `prepare.py`를 재사용한다.

가중치, 원 데이터, 파형 캐시, 기록별 표현·예측, SAE 체크포인트, 공식 저장소 복제본은 Git에 넣지 않았다. 그림은 서버의 `$IB_ROOT/report/`에 보존하므로 보고서의 그림 링크는 로컬 산출물이 있어야 열린다. EchoNext 다운로드 검증 도구는 이 브랜치의 최종 변경에서 제외했다.

## 완료한 설정

| 항목 | 설정 |
|---|---|
| 공식 코드 | `JayDuan123/2027-kdd-ECG-InterpBench`, 커밋 `de4e19d9ee8786eadef9d6530a01d585f933e8fc` |
| 모델 | 학습 A0·v2, 공유 초기화 0의 무작위 A0·v2 |
| 데이터 | PTB-XL 21,799건, 공식 환자 분할 15,149 / 3,325 / 3,325건 |
| 개념 | 공식 12SL·ECGDeli 측정값 49개 |
| 표현 | 12개 블록의 float32 residual 평균. CLS·채널 ID 0 제외 |
| 선택 층 | 0, 3, 6, 8, 11 |
| SAE | E=1/4/8/16/32, k=96, seed=4311/4312/4313, 8,000스텝 |
| 비교 | 300셀 전부. 충실도 통과 비율은 별도 보고 지표 |
| 환자 bootstrap | 2,000회, seed 20260714, 모든 셀에서 같은 환자 재표집 |
| Dense | ridge alpha=10, train 선택 원 좌표, 공통 무작위 사전 20시드 |
| 무작위 백본 반복 | dense는 초기화 0/1/2, SAE는 초기화 0 |

사전등록의 `amendments`가 최초 지시의 셀 제외·중단 규칙보다 우선한다. 현재 측정 도구의 중단 기준은 재구성 R²<0.90인 셀이 엄격한 과반인 경우다. dead 비율은 셀 제외나 중단에 사용하지 않는다. 상세 분모와 자원 제한은 변경 이력과 보고서에 있다.

## 환경과 로컬 입력

공식 재평가에는 이 디렉토리의 `requirements.txt`를 사용한다. 이전 `../interp/requirements.txt`는 이전 실험의 실행 환경 기록이며 NumPy 2.4.4를 포함한다. 공식 코드의 `np.trapz`와 호환되도록 이번 환경은 NumPy 2.3.5로 고정했다. GPU는 CUDA 12.8 이상을 지원해야 한다.

```bash
export IB_ROOT="$PWD/outputs/heartlang-interpbench"
python3 -m venv "$IB_ROOT/venv"
"$IB_ROOT/venv/bin/python" -m pip install -r HeartLang/scripts/interpbench/requirements.txt
git clone https://github.com/JayDuan123/2027-kdd-ECG-InterpBench "$IB_ROOT/interpbench"
git -C "$IB_ROOT/interpbench" checkout --detach de4e19d9ee8786eadef9d6530a01d585f933e8fc
"$IB_ROOT/venv/bin/python" -m pip install -e "$IB_ROOT/interpbench" -c HeartLang/scripts/interpbench/requirements.txt
```

이 명령은 환경 준비용이다. 실제 전체 실행은 사전등록·완료 영수증과 아래 로컬 입력을 전제로 한다. 완료된 실험 루트를 덮어쓰지 않는다.

- PTB-XL v1.0.3의 100 Hz `filename_lr` 원본과 PTB-XL+의 공식 측정 특징.
- `$PROJECT/outputs/heartlang-interpretability/weights/`의 검증한 A0·v2 백본/VQ 네 파일.
- 같은 이전 실험 루트의 `prepared/raw/`에 있는 검증한 비정규화 파형 캐시와 원천 영수증.
- 현재 실험 루트의 공식 manifest, 전처리 캐시, 사전등록과 실행 영수증. 서버별 원본 경로와 입력 해시는 각 `config.json`에서 확인한다.

`manifest.py`는 공식 코드가 요구하는 `1.0.3` 하위 경로에 맞춰 원 데이터를 가리키는 호환 디렉토리를 만든다. StandardScaler는 공식 train에만 적합하며 이전 fold 기반 정규화 캐시는 재사용하지 않는다.

## 주요 진입점

| 단계 | 코드 |
|---|---|
| 공식 코드·단위 테스트 기록 | `preparation.py`, `manifest.py` |
| 사전등록·승인된 변경 | `preregister.py`, `amend.py`, `policy.py` |
| 입력·12층 표현 | `adapter.py` |
| 연결 확인·활성 이상치 | `sanity.py`, `outliers.py` |
| 현행 백그라운드 실행 | `launch.py`, `resume_run.py` |
| 공식 SAE 셀 | `grid.py` → 공식 `run_multiscale_sae_task.py` |
| 독립 dense | `dense.py` → 공식 readout 함수 |
| 감사·재현성·환자 bootstrap | `postprocess.py` → 공식 스크립트 |
| 300셀 공통 폭 AUC·짝지은 CI | `summarize_all.py` → 공식 `log_auc`, `interval`, `paired_p_value`, `bh_adjust` |
| 현재 보고서·그림 | `report.py`, `report_amended.py`, `plots_amended.py` |

`first_stage.py`와 `continue_run.py`는 최초 중단 규칙의 실행 이력이다. 변경 후 실행은 `resume_run.py`를 사용했다. 실제 PID·단계·오류는 `$IB_ROOT/progress.json`, `$IB_ROOT/amendment1/`, `$IB_ROOT/amendment1.log`에 있다. `launch.py`는 이중 fork, 별도 세션, SIGHUP 무시와 입출력 분리로 SSH 종료 후에도 실행을 유지한다.

공식 코드와 등록 manifest를 준비한 환경에서는 다음 검증을 실행할 수 있다. 가상 300셀이 모두 충실도 기준에 미달해도 제외 없이 집계되는지와, 해석적으로 알려진 AUC·짝지은 차이·환자 CI가 맞는지 확인한다. GPU 학습이나 실제 측정 결과 재평가는 수행하지 않는다.

```bash
"$IB_ROOT/venv/bin/python" HeartLang/scripts/interpbench/test_all_cells_summary.py
```

기존 산출물에서 보고서만 다시 생성하는 명령은 다음과 같다.

```bash
"$IB_ROOT/venv/bin/python" HeartLang/scripts/interpbench/report.py --root "$IB_ROOT"
```
