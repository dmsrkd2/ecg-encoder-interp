# 실행 범위와 입력 준비

## 기존 README 수치 검증

저장소 루트에서 다음 명령을 실행하면 Git 이력의 [원 집계 네 파일](results/provenance.json)을 SHA-256으로 확인하고 박동 검출, 두 VQ 모델의 진단 성능, 임상 접근성 결과를 다시 읽는다. 파형이나 GPU 없이 표준 Python과 Git만으로 확인할 수 있다.

```bash
python scripts/reproduce_readme.py --check
```

검증기는 집계 CSV 세 개를 바이트 단위로 대조하고, README의 검출 수치, 분류기 세 시드 표·신뢰구간 요약, 임상 접근성 수치가 원 집계와 다르면 실패한다. `--write`는 같은 입력으로 해당 CSV와 README의 표시된 세 구간을 갱신한다. 얕게 복제해 원 커밋이 없으면 아래 명령으로 가져온다.

```bash
git fetch --depth=1 --filter=blob:none origin 79bb673ac2398ae6771ebd27a953540fdad32fa9
```

원 실험의 로컬 산출물이 있으면 해당 경로를 같은 검증기에 지정한다. 생략한 실험은 Git 원 집계에서 읽으며, 실행 시 각 실험의 출처를 표시한다. `PHASE1B`는 MIMIC·CSN의 `summary.json`이 있는 상위 폴더, `DIAGNOSTIC_JSON`은 백본 30에포크에서 분류기 세 시드를 집계한 JSON, `CLINICAL_SUMMARY`는 `model_auc.csv`와 `model_contrasts.csv`가 있는 폴더다.

```bash
python scripts/reproduce_readme.py --check \
  --phase1b-root "$PHASE1B" --diagnostic-json "$DIAGNOSTIC_JSON" \
  --clinical-summary "$CLINICAL_SUMMARY"
```

기존 진단 표는 라벨 100%와 1%의 12개 조건을 공개했다. 원 진단 집계에는 10%까지 포함해 18개 조건이 필요하다. 최신 네 모델 시드 0 표는 [별도의 비교 실행기](../experiments/heartlang-matched-three/README.md)로 생성한다.

## 데이터 없이 보는 결과 데모

저장소 루트에서 Python 3.10 이상을 사용한다.

```bash
python -m pip install -r requirements.txt
python scripts/render_demo.py
```

작은 집계 CSV에서 `docs/assets/detection-improvement.svg`, `clinical-accessibility.svg`를 만든다. 의료 데이터·GPU·학습 가중치·API Key가 필요하지 않다. 다른 폴더에 출력하려면 `--output-dir /원하는/경로`를 사용한다. 모델 예측을 실행하는 데모와는 구분한다.

## 실제 모델 코드

세 흐름은 서로 다른 실행 환경에서 개발됐다. 루트 `requirements.txt`는 그림 데모용이며 전체 학습 환경이 아니다.

| 흐름 | 진입점 | 환경·입력 |
|---|---|---|
| 박동 분할과 A0–v2 학습 | `HeartLang/scripts/a0prime/experiment.py` | `HeartLang/requirements.txt`에 원 환경 기록. 로컬 데이터·캐시와 CUDA PyTorch 필요 |
| 임상 해석 가능성 | `HeartLang/scripts/interpbench/` | 디렉터리의 `requirements.txt`, 고정 공식 InterpBench 소스, PTB-XL·PTB-XL+와 고정 백본 가중치 |
| A0·A0′v2·8축·v2+8축 비교 | [8축 학습 및 네 모델 평가](../experiments/heartlang-matched-three/README.md) | MIMIC 검증 분할에서 교사 100에포크, 훈련 분할에서 백본 30에포크, 고정 백본의 선형 평가 시드 0 |

GPU에 맞는 PyTorch/CUDA를 사용한다. 원 8축 실행 환경은 Python3.9·PyTorch2.3이고, 공식 임상 평가는 별도 Python3.11·CUDA12.8 환경이다. 두 환경을 하나의 동일한 실행 환경으로 표현하지 않는다. 이번 제출 정리에서 전체 학습을 다시 실행한 것은 아니다.

### 박동 검출과 토큰 절단

`PATHS`에 로컬 MIMIC·CSN 자료와 준비된 배열 경로를 지정한 [paths.yaml](../HeartLang/configs/paths.yaml)의 절대 경로를 설정한다. `WORK`에는 새 산출물을 저장할 절대 경로를 지정한다. 아래 명령은 저장소 루트에서 실행한다. CSN 배열을 이미 준비한 실행에서는 첫 번째 Python 명령을 생략할 수 있다.

```bash
export PHASE1B="$WORK/phase1b"
(
  cd HeartLang || exit 1
  set -e
  python -m scripts.a0prime.prepare_downstream_npy --paths "$PATHS" --datasets CSN
  python -m scripts.a0prime.compare_preprocessing --paths "$PATHS" \
    --datasets MIMIC-IV-ECG --output-dir "$WORK/phase1"
  python -m scripts.a0prime.compare_preprocessing --phase1b --paths "$PATHS" \
    --datasets MIMIC-IV-ECG CSN --phase1-records "$WORK/phase1/a0_vs_a0prime" \
    --output-dir "$PHASE1B"
)
```

첫 비교는 MIMIC의 고정된 2만 건을 선정한다. 두 번째 비교의 `mimic/summary.json`과 `csn/summary.json`이 공개 CSV의 입력이다. CSN은 [MERL 고정 분할](../THIRD_PARTY.md)의 CSV를 `HeartLang/datasets/dataset_preprocess/CSN/`에 준비한다.

### 기존 두 VQ 모델의 진단 평가

`PHASE2`에는 기존 Phase 2 실행 경로를 지정한다. 저장된 시험 예측이 있으면 아래 명령만으로 A0와 A0′v2의 30에포크 결과를 집계한다. 여섯 과제, 세 라벨 비율, 분류기 시드 0·1·2, 두 모델의 예측 파일 총 108개를 대조한다. 출력에는 기록 단위 2,000회 대응 부트스트랩 구간이 포함된다.

```bash
export DIAGNOSTIC_JSON="$WORK/diagnostic_epoch30.json"
python HeartLang/scripts/a0prime/diagnostic_epoch30.py aggregate \
  --artifact-root "$PHASE2" --output "$DIAGNOSTIC_JSON"
```

선형 분류기부터 다시 학습하려면 같은 실행기의 `probe`를 사용한다. 이 명령은 원래 200에포크 학습률 일정의 **30에포크 체크포인트** 두 개와 각각의 사전학습 설정, 다운스트림 캐시·라벨·고정 분할을 읽는다. 한 GPU에서 분류기를 학습한 뒤 같은 집계를 수행한다. 실행 조건만 보려면 `plan`을 사용한다.

```bash
python HeartLang/scripts/a0prime/diagnostic_epoch30.py plan
python HeartLang/scripts/a0prime/diagnostic_epoch30.py probe \
  --artifact-root "$PHASE2" --output "$DIAGNOSTIC_JSON"
```

원자료에서 다운스트림 캐시를 준비할 때 CPSC2018과 CSN은 MERL 분할을, PTB-XL은 `ptbxl_database.csv`와 보존된 benchmark 라벨 집계 함수를 사용한다. [학습 코드와 입력 준비](../HeartLang/README.md)

### 임상 해석 가능성

[실행 안내](../HeartLang/scripts/interpbench/README.md)에 따라 등록된 300셀 실행의 요약을 새 폴더에 작성하고 그 경로를 `CLINICAL_SUMMARY`로 사용한다. 모델별 상관 AUC는 `model_auc.csv`, 사전학습 전후의 대응 신뢰구간은 `model_contrasts.csv`에서 읽는다. 등록 자료가 없으면 위 Git 원 집계 경로로 공개 결과를 검증할 수 있다.

### 8축 학습과 네 모델 비교

다음 명령은 표준 Python만 사용한다. 데이터나 학습을 요구하지 않는다.

```bash
python experiments/heartlang-matched-three/reference/verify.py
```

[실행 안내](../experiments/heartlang-matched-three/README.md)에는 두 8축 실험의 교사 데이터 준비, 백본 학습, 6개 과제의 선형 평가 및 집계 명령이 있다. 기존 A0와 A0′v2는 Phase 2의 백본 30에포크·분류기 시드 0 예측을 사용한다. [공개 CSV](results/paper8_comparison.csv)에서 18개 조건의 네 모델 점수를 바로 확인할 수 있다.

교사와 백본에 같은 MIMIC 기록을 사용했던 이전 세 모델 실험은 [이전 실행 안내](../experiments/heartlang-matched-three/legacy-matched-three.md)에 기록했다.

## 공개 범위

데이터와 결과별 출력은 `.gitignore`로 제외한다.
