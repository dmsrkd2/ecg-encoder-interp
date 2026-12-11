# ECG-InterpBench 임상 접근성 평가

사전학습된 VQ 백본 두 개(기존 분할 `A0`, 개선 분할 `A0prime_v2`)와 같은 구조의 무작위 백본 두 개에서 PTB-XL의 자동 임상 측정값 49개를 얼마나 잘 읽을 수 있는지 평가했다. 두 무작위 백본은 같은 초기 가중치를 공유한다. 각 모델에서 5개 층, 5개 SAE 폭, 3개 SAE 시드를 조합한 75셀을 모두 사용했다. [평가 방법](../../../docs/methods.md) | [모델별 상관 AUC와 95% 신뢰구간](../../../docs/results/clinical_accessibility.csv)

## 공개 집계표로 그림 그리기

저장소 최상위에서 아래 명령을 실행하면 `docs/assets/clinical-accessibility.svg`와 박동 검출 그림을 생성한다. 이 단계의 입력은 저장소 안의 집계 CSV다.

```bash
python -m pip install -r requirements.txt
python scripts/render_demo.py
```

## 기존 등록 실행에서 AUC와 신뢰구간 다시 계산하기

완료된 실행 디렉터리에서 환자 단위 부트스트랩 결과를 읽어 집계한다. 공식 코드가 사용한 Python 3.11 환경과 NumPy 2.3.5를 사용한다. 아래 명령은 저장소 최상위에서 실행한다. `IB_ROOT`는 등록 실행 디렉터리로, `IB_PY`는 해당 환경의 Python으로 설정한다.

| 등록 실행의 입력 | 용도 |
|---|---|
| `preregistration.json`과 마지막 amendment의 `manifest`가 가리키는 CSV | 네 모델의 층, 폭, SAE 시드와 300개 셀의 구성. manifest의 `metrics` 경로에서 원래 검증 지표 JSON을 읽을 수 있어야 한다. |
| `interpbench/` | 고정된 공식 소스와 `configs/concepts.csv`의 임상 개념 정의 |
| `results/multiscale_sae/patient_bootstrap/task_*/test_patient_bootstrap.{json,npz}` | 셀별 추정값과 같은 시험 환자를 짝지어 재추출한 2,000회 결과 |
| `results/audit_*/stability_model_profiles.csv`, `dense/*/layer_*/summary.csv` | 시드 간 안정성과 dense 대조군 집계 |

```bash
IB_ROOT="$PWD/outputs/heartlang-interpbench"
IB_PY="$IB_ROOT/venv/bin/python"
"$IB_PY" -B HeartLang/scripts/interpbench/summarize_all.py \
  --root "$IB_ROOT" --output-dir "$PWD/outputs/clinical-summary-replay"
```

`--output-dir`에 새 경로나 빈 디렉터리를 지정하면 집계가 모두 성공한 뒤에만 결과가 그 위치에 나타난다. 생략하면 학습 실행기가 사용하는 `$IB_ROOT/results/all_cells_summary/`에 쓴다. `complete.json`에는 출력 해시와 포함한 셀 수가 기록된다. [집계 코드](summarize_all.py)

- `model_auc.csv`에서 `family=ALL`, `metric=semantic_alignment`인 네 행이 공개 모델별 표의 출처다. `auc`는 시험 절대상관을 다섯 SAE 폭에 걸쳐 적분한 값이며, `ci_low`와 `ci_high`는 환자 부트스트랩 95% 구간이다.
- `model_contrasts.csv`의 같은 지표에는 두 모델의 차이와 대응 신뢰구간이 있다. 각 반복에서 같은 환자 표본으로 얻은 값을 빼므로 모델별 구간만으로 이 차이 구간을 복원할 수 없다. [원 집계 파일과 해시](../../../docs/results/provenance.json)

### 전체 실험 보고서 생성

완료된 등록 실행의 작업용 사본에 기본 요약 경로 `results/all_cells_summary/`, 셀 지표, `progress.json`, dense 완료 기록이 있으면 아래 명령으로 원 보고서를 다시 만든다. `IB_WORK`에는 사본 경로를 지정한다. 보고서는 사본의 `report/`에 그림과 실행 기록을 쓰고, 현재 체크아웃의 `HeartLang/reports/`에 Markdown과 집계 CSV를 쓴다. 보존하려는 기존 보고서가 있다면 별도 체크아웃에서 실행한다. [보고서 진입점](report.py)

```bash
IB_WORK="$PWD/outputs/heartlang-interpbench-work"
"$IB_PY" -B HeartLang/scripts/interpbench/report.py --root "$IB_WORK"
```

## 원 신호에서 평가하는 데 필요한 자료와 코드

PTB-XL 1.0.3 파형과 PTB-XL+ 1.0.1 측정값, 공식 환자 분할, 각 VQ 모델의 고정 체크포인트, 입력 전처리 캐시를 별도로 준비한다. 임상 접근성 평가 환경은 아래와 같이 새 작업 디렉터리에 준비할 수 있다. [공식 InterpBench 고정 커밋](https://github.com/JayDuan123/2027-kdd-ECG-InterpBench/tree/de4e19d9ee8786eadef9d6530a01d585f933e8fc)

```bash
IB_WORK="$PWD/outputs/heartlang-interpbench-work"
mkdir -p "$IB_WORK"
python3.11 -m venv "$IB_WORK/venv"
"$IB_WORK/venv/bin/python" -m pip install -r HeartLang/scripts/interpbench/requirements.txt
git clone https://github.com/JayDuan123/2027-kdd-ECG-InterpBench "$IB_WORK/interpbench"
git -C "$IB_WORK/interpbench" checkout --detach de4e19d9ee8786eadef9d6530a01d585f933e8fc
"$IB_WORK/venv/bin/python" -m pip install -e "$IB_WORK/interpbench" -c HeartLang/scripts/interpbench/requirements.txt
```

| 단계 | 진입점과 필요한 자료 |
|---|---|
| 공식 데이터, 실행 등록 | [manifest.py](manifest.py), [preregister.py](preregister.py), [amend.py](amend.py). 기존 실행의 등록 과정은 공식 테스트 로그와 참조 체크포인트 해시를 확인한다. |
| 파형 전처리, 층별 표현 추출 | [adapter.py](adapter.py)는 이전 실행의 파형 캐시와 완료 기록을 `outputs/heartlang-interpretability/prepared/raw/`에서 읽는다. [입력 준비](../interp/prepare.py) | [가중치 연결](../interp/model_io.py) |
| SAE 학습, 대조군 | [grid.py](grid.py), [resume_run.py](resume_run.py). 후자는 최초 E=8 단계와 300셀 변경 등록을 마친 실행을 이어가며 이전 보고서 또는 그 스냅샷을 사용한다. |
| 환자 재추출, 감사 | [postprocess.py](postprocess.py)는 셀별 공식 bootstrap과 안정성 감사를 실행한다. |

공개 CSV에는 네 모델의 집계값이 들어 있다. 셀별 부트스트랩 배열, 등록 파일, 환자별 표현과 가중치가 필요한 재집계, 재학습의 범위는 [재현 안내](../../../docs/reproduction.md)에 정리했다.
