# 실행 범위와 입력 준비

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

### 박동 분할

`HeartLang/configs/paths.yaml`의 예시 경로를 로컬 경로로 바꾼다. 표준 전처리, 캐시, 교사→백본→선형 평가 순서다.

```bash
cd HeartLang
python scripts/a0prime/prepare_downstream_npy.py --help
python scripts/a0prime/cache_mimic.py --help
python scripts/a0prime/experiment.py --help
```

CPSC2018·CSN은 사용한 MERL 고정 분할 CSV가 필요하다. 개별 행은 제출 최신 파일에서 제외했으므로 [출처 안내](../THIRD_PARTY.md)의 고정 원본에서 준비하고 `datasets/dataset_preprocess/{CPSC2018,CSN}/`에 둔다. PTB-XL은 원본 `ptbxl_database.csv`와 보존한 benchmark 라벨 집계 함수를 쓴다. 전처리된 데이터·캐시·가중치와 서버별 원래 실행 목록은 함께 게시하지 않는다.

### 임상 해석 가능성

[실행 안내](../HeartLang/scripts/interpbench/README.md)를 따른다. 원래 완료 실행의 모델·입력·공식 manifest·사전등록 파일이 있어야 원 실행을 이어갈 수 있다. 예측별 출력·임상 라벨 행 대신 공개한 집계만으로는 SAE 학습을 재개할 수 없다. 원래 결과를 재생성하려면 사용 권한이 있는 원자료와 고정 입력을 별도로 준비해야 한다.

### 8축 학습과 네 모델 비교

다음 명령은 표준 Python만 사용한다. 데이터나 학습을 요구하지 않는다.

```bash
python experiments/heartlang-matched-three/reference/verify.py
```

[실행 안내](../experiments/heartlang-matched-three/README.md)에는 두 8축 실험의 교사 데이터 준비, 백본 학습, 6개 과제의 선형 평가 및 집계 명령이 있다. 기존 A0와 A0′v2는 Phase 2의 백본 30에포크·분류기 시드 0 예측을 사용한다. [공개 CSV](results/paper8_comparison.csv)에서 18개 조건의 네 모델 점수를 바로 확인할 수 있다.

교사와 백본에 같은 MIMIC 기록을 사용했던 이전 세 모델 실험은 [이전 실행 안내](../experiments/heartlang-matched-three/legacy-matched-three.md)에 기록했다.

## 공개 범위

데이터와 결과별 출력은 `.gitignore`로 제외한다.
