<div align="center">

# ECG 박동 분할 개선과 임상 해석 가능성

<strong>임상 정보를 보존하는 ECG 인코더를 향해</strong>

![Research](https://img.shields.io/badge/Research-ECG-17745B?style=flat-square)
![Period](https://img.shields.io/badge/Development-2026.09%E2%80%93Present-526D62?style=flat-square)
![Status](https://img.shields.io/badge/Status-Project_I_Completed-17745B?style=flat-square)

[프로젝트 소개](#프로젝트-소개) · [결과 데모](#결과-데모) · [소스코드](#소스코드와-실행) · [개발 이력](#개발-이력)

<img src="docs/assets/beat-tokenization.png" width="900" alt="박동 분할 개념도. 위는 박동마다 분할한 경우, 아래는 잘못 검출한 지점이 토큰을 추가로 나눈 경우입니다.">

<sub>박동 하나를 어디서 자르느냐가 모델의 입력을 바꿉니다.</sub>

</div>

## 프로젝트 소개

ECG를 Transformer에 넣기 전에 <strong>어떻게 박동으로 나누고 토큰으로 표현하는지</strong>가 진단 성능과 임상 정보 보존에 미치는 영향을 연구합니다. HeartLang을 출발점으로, 모델 구조와 학습 조건을 맞춘 비교를 통해 입력 설계의 효과를 확인했습니다.

| 항목 | 내용 |
|---|---|
| 수업 | <strong>건국대학교 2026학년도 2학기 졸업프로젝트 I (3177-003)</strong> |
| 소속 · 팀원 | 컴퓨터공학부 · <strong>부은강, 안정현</strong> |
| 개발 기간 | <strong>2026.09–Present</strong> |
| 중간 결과물 | 박동 분할 개선 구현, 진단 성능 비교, ECG-InterpBench 임상 해석 가능성 평가 |
| 후속 결과 | A0·v2 입력 각각에서 기존 VQ와 임상 8축을 조합한 네 모델의 진단 성능 비교 |

### 주요 기능과 연구 흐름

| 흐름 | 구현한 기능 | 상태 |
|---|---|---|
| <strong>① 박동 분할 개선</strong> | 12리드 기반 R파 검출, 박동별 기저선 보정, 실제 이웃 파형을 쓰는 교사 입력, 자기 박동 구간의 입력·손실 마스킹 | 개발·평가 완료 |
| <strong>② 임상 해석 가능성 평가</strong> | 층별 표현 추출, 희소 오토인코더(SAE), 임상 측정값 49개와의 상관 평가, 무작위 가중치 대조 | 개발·평가 완료 |
| <strong>③ 임상 8축 표현</strong> | 파형 복원과 8개 측정값 학습을 결합한 교사, 6개 진단 과제에서 네 모델의 선형 평가 | 개발·평가 완료 |

## 결과 데모

박동 검출 개선부터 진단 성능, 임상 정보 보존까지 완료한 실험의 핵심 결과를 정리했습니다. 결과 그림과 집계 데이터, 그림을 재생성하는 코드를 함께 제공합니다.

### 1. 박동 검출과 토큰 절단 개선

![기존 A0와 개선 v2의 심박수 오차, 이중 심박수 검출 비율, 256토큰 초과 비율 비교](docs/assets/detection-improvement.svg)

<!-- BEGIN generated: detection -->

MIMIC-IV-ECG 2만 기록 코호트에서 심박수 오차는 **14.14 → 1.45 bpm**, 심박수를 약 두 배로 검출한 비율은 **9.44 → 0.06%**였습니다. CSN에서 256토큰을 초과한 기록은 **21.22 → 9.66%**였습니다.

<!-- END generated: detection -->

<details>
<summary>PTB-XL 파형에서 검출 위치 비교하기</summary>

<img src="docs/assets/ecg-example.png" width="950" alt="PTB-XL 파형의 박동 검출 예시. 빨간 아래쪽 삼각형은 기존 검출 위치, 녹색 표시는 데이터셋의 기준 위치입니다.">

PTB-XL 파형에서 빨간 표시는 기존 검출 위치, 녹색 표시는 기준 위치입니다.

</details>

### 2. 박동 분할과 8축 표현에 따른 진단 성능

박동 분할 방식(A0, A0′ v2)과 백본이 예측할 값(VQ 코드, 임상 8축)을 조합해 네 모델을 비교했습니다. 교사는 MIMIC-IV-ECG 검증 분할 80,004건에서 100에포크 학습했습니다. 백본은 훈련 분할 720,031건에서 200에포크 학습률 일정을 적용한 뒤 30에포크 체크포인트를 고정했습니다.

아래는 훈련 라벨 100%를 사용한 시드 0 선형 분류기의 시험 macro-AUROC입니다. 시험 양성 10건 이상, 음성 1건 이상인 라벨을 과제별로 평균했습니다.

| 평가 과제 | A0 VQ | A0′ v2 VQ | A0 8축 | A0′ v2 8축 |
|---|---:|---:|---:|---:|
| PTB-XL · 진단 대분류 | 0.8748 | 0.8874 | 0.8831 | 0.8988 |
| PTB-XL · 진단 세부 분류 | 0.8720 | 0.8923 | 0.8963 | 0.9196 |
| PTB-XL · 파형 모양 | 0.8015 | 0.8151 | 0.8113 | 0.8412 |
| PTB-XL · 리듬 | 0.8810 | 0.8878 | 0.8908 | 0.9127 |
| CPSC2018 | 0.7753 | 0.9026 | 0.8314 | 0.9212 |
| CSN | 0.8894 | 0.9086 | 0.9015 | 0.9250 |

A0′ v2 8축은 라벨 100%와 10%에서 각각 여섯 과제 모두 가장 높은 점수를 기록했습니다. 1%에서는 네 과제에서 가장 높았습니다. PTB-XL 진단 대분류는 A0 8축(0.8149), 파형 모양은 A0′ v2 VQ(0.6451)가 가장 높았습니다. [18개 조건의 네 모델 점수와 전체 라벨 평균](docs/results/paper8_comparison.csv) · [평가 방법](docs/methods.md)

<details>
<summary>이전 A0·v2 VQ 비교 보기 · 분류기 시드 3개 평균과 신뢰구간</summary>

이전 보고서는 같은 30에포크 VQ 백본 두 개를 분류기 시드 0·1·2로 평가했습니다. 아래 표는 시드별 시험 macro-AUROC의 산술평균입니다.

<!-- BEGIN generated: diagnostic -->

| 평가 과제 | 라벨 100% · 기존 A0 | 라벨 100% · 개선 v2 | 라벨 1% · 기존 A0 | 라벨 1% · 개선 v2 |
|---|---:|---:|---:|---:|
| PTB-XL · 진단 대분류 | 0.875 | 0.887 | 0.767 | 0.799 |
| PTB-XL · 진단 세부 분류 | 0.871 | 0.892 | 0.670 | 0.720 |
| PTB-XL · 파형 모양 | 0.801 | 0.813 | 0.613 | 0.645 |
| PTB-XL · 리듬 | 0.880 | 0.887 | 0.626 | 0.702 |
| CPSC2018 | 0.774 | 0.902 | 0.594 | 0.710 |
| CSN | 0.890 | 0.908 | 0.716 | 0.704 |

라벨 100%에서 v2의 평균 AUROC가 더 높은 과제는 6/6개였고, 차이의 95% 신뢰구간 하한이 0보다 큰 과제는 4/6개였습니다. 라벨 1%에서는 5/6개 과제에서 평균 AUROC가 더 높았습니다. [평가 방법](docs/methods.md) · [과제별 차이와 95% 신뢰구간](docs/results/diagnostic_performance.csv)

<!-- END generated: diagnostic -->

</details>

### 3. 학습 전에도 임상 정보가 보이는가

![기존·개선 분할에서 무작위 가중치와 사전학습 모델의 임상 접근성 상관 AUC 비교 및 환자 신뢰구간](docs/assets/clinical-accessibility.svg)

<!-- BEGIN generated: clinical -->

무작위 가중치에서 측정한 상관 AUC는 A0 **0.302**, v2 **0.385**였습니다. 사전학습한 v2의 상관 AUC는 **0.383**입니다. 사전학습 후 값에서 무작위 가중치의 값을 뺀 차이의 95% 신뢰구간은 **[-0.0056, 0.0015]**였습니다. 이 구간은 0을 포함해 사전학습 전후의 차이를 확인하기 어려웠습니다.

<!-- END generated: clinical -->

상관 AUC는 임상 측정값이 모델 특징 하나에서 <strong>얼마나 잘 판독되는지</strong>를 나타냅니다. ECG-InterpBench의 49개 임상 측정값으로 평가했습니다. [평가 방법](docs/methods.md) · [모델별 결과와 95% 신뢰구간](docs/results/clinical_accessibility.csv)

## 소스코드와 실행

| 목적 | 주요 소스 |
|---|---|
| 박동 분할·기저선 보정 | [QRSTokenizer.py](HeartLang/QRSTokenizer.py), [a0prime_tokenizer.py](HeartLang/a0prime_tokenizer.py) |
| 교사·백본 학습 및 선형 평가 | [HeartLang 실행 안내](HeartLang/README.md), [조건을 맞춘 실행기](HeartLang/scripts/a0prime/experiment.py) |
| 공식 임상 해석 가능성 평가 | [InterpBench 어댑터·실행 안내](HeartLang/scripts/interpbench/README.md) |
| A0·v2 입력과 임상 8축·VQ의 네 모델 비교 | [8축 실험 실행 안내](experiments/heartlang-matched-three/README.md) |
| 데이터 없이 결과 그림 재생성 | [render_demo.py](scripts/render_demo.py) |

<strong>가벼운 결과 데모 실행</strong> — Python 3.10 이상에서:

```bash
python -m pip install -r requirements.txt
python scripts/reproduce_readme.py --check
python scripts/render_demo.py
```

첫 번째 Python 스크립트는 보관한 실험 집계에서 기존 README의 세 결과와 CSV를 다시 계산해 대조합니다. 두 번째는 집계 CSV로 결과 그림 두 장을 생성합니다. 로컬 실험 출력으로 검증하는 명령과 전체 학습·평가 방법은 [재현 안내](docs/reproduction.md)에 있습니다.

```text
HeartLang/                            박동 분할·학습·임상 평가 구현
experiments/heartlang-matched-three/  후속 8축 모델 및 고정한 참조 소스
scripts/render_demo.py               집계 결과 데모 생성
docs/assets/                        박동 분할 개념도와 결과 그림
docs/results/                       작은 집계 CSV와 출처
```

## 개발 이력

박동 분할 개선, 임상 해석 가능성 평가, 후속 8축 모델의 개발 과정을 커밋 이력에서 확인할 수 있습니다.

[박동 분할 v2 구현](https://github.com/dmsrkd2/ecg-tokenizer/commit/1b1daa0) · [30에폭 진단 성능 비교](https://github.com/dmsrkd2/ecg-tokenizer/commit/8046a2f) · [공식 InterpBench 평가·분석](https://github.com/dmsrkd2/ecg-tokenizer/commit/d5bc5e3) · [후속 8축 비교 구현](https://github.com/dmsrkd2/ecg-tokenizer/commit/629e9e2) · [전체 커밋 이력](https://github.com/dmsrkd2/ecg-tokenizer/commits/main/)

## 데이터와 출처

데모에는 실험 집계 CSV, 결과 그림, 박동 분할 개념도와 PTB-XL 검출 예시를 포함했습니다.

HeartLang과 ECG-InterpBench를 기반으로 개발했습니다. 외부 코드의 출처·기존 라이선스와 데이터 준비 정보는 [THIRD_PARTY.md](THIRD_PARTY.md)에 정리했습니다. [결과 출처·원 집계 해시](docs/results/provenance.json)
