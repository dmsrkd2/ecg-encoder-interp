<div align="center">

# ECG 박동 분할 개선과 임상 해석 가능성

**임상 정보를 보존하는 ECG 인코더를 향해**

![Research](https://img.shields.io/badge/Research-ECG-17745B?style=flat-square)
![Period](https://img.shields.io/badge/Development-2026.09%E2%80%93Present-526D62?style=flat-square)
![Status](https://img.shields.io/badge/Status-Project_I_Completed-17745B?style=flat-square)

[프로젝트 소개](#프로젝트-소개) · [결과 데모](#결과-데모) · [소스코드](#소스코드와-실행) · [개발 이력](#개발-이력)

<img src="docs/assets/beat-tokenization.png" width="900" alt="발표자료의 박동 분할 개념도. 위는 박동마다 분할한 경우, 아래는 잘못 검출한 지점이 토큰을 추가로 나눈 경우입니다.">

<sub>박동 하나를 어디서 자르느냐가 모델의 입력을 바꿉니다. 발표자료의 설명용 개념도입니다.</sub>

</div>

## 프로젝트 소개

ECG를 Transformer에 넣기 전에 **어떻게 박동으로 나누고 토큰으로 표현하는지**가 진단 성능과 임상 정보 보존에 미치는 영향을 연구합니다. HeartLang을 출발점으로, 모델 구조와 학습 조건을 맞춘 비교를 통해 입력 설계의 효과를 확인했습니다.

| 항목 | 내용 |
|---|---|
| 수업 | **건국대학교 2026학년도 2학기 졸업프로젝트 I (3177-003)** |
| 소속 · 팀원 | 컴퓨터공학부 · **부은강, 안정현** |
| 개발 기간 | **2026.09–Present** |
| 중간 결과물 | 박동 분할 개선 구현, 진단 성능 비교, ECG-InterpBench 임상 해석 가능성 평가 |
| 후속 개발 | 임상 측정값을 직접 학습하는 8축 표현과 기존 VQ 표현의 비교 |

### 주요 기능과 연구 흐름

| 흐름 | 구현한 기능 | 상태 |
|---|---|---|
| **① 박동 분할 개선** | 12리드 기반 R파 검출, 박동별 기저선 보정, 실제 이웃 파형을 쓰는 교사 입력, 자기 박동 구간의 입력·손실 마스킹 | 개발·평가 완료 |
| **② 임상 해석 가능성 평가** | 층별 표현 추출, 희소 오토인코더(SAE), 임상 측정값 49개와의 상관 평가, 무작위 가중치 대조 | 개발·평가 완료 |
| **③ 임상 8축 표현** | 파형 복원과 8개 측정값 학습을 결합한 교사, 세 모델의 조건을 맞춘 학습·선형 평가 파이프라인 | 구현 공개 · 결과 비교 진행 중 |

## 결과 데모

아래는 **실제로 완료한 실험의 집계 결과**입니다. GitHub에서 바로 볼 수 있으며 별도 서비스나 의료 데이터 다운로드가 필요하지 않습니다. 그림을 다시 그리는 실행 방법은 아래에 있습니다.

### 1. 박동 검출과 토큰 절단 개선

![기존 A0와 개선 v2의 심박수 오차, 이중 심박수 검출 비율, 256토큰 초과 비율 비교](docs/assets/detection-improvement.svg)

MIMIC-IV-ECG 2만 기록 코호트에서 심박수 오차는 **14.14 → 1.45 bpm**, 심박수를 약 두 배로 검출한 비율은 **9.44 → 0.06%**였습니다. CSN에서 256토큰을 초과한 기록은 **21.22 → 9.66%**로 줄었습니다. 심박수의 참조는 기계 측정값이며, 수동 박동 정답은 아닙니다. 검출기마다 유효 심박수 기록 수가 다릅니다.

<details>
<summary>발표자료의 실제 ECG 검출 오류 예시 보기</summary>

<img src="docs/assets/ecg-example.png" width="950" alt="발표자료에 사용한 PTB-XL 파형 예시. 빨간 아래쪽 삼각형은 기존 검출 위치, 녹색 표시는 데이터셋의 기준 위치입니다.">

발표자료에 사용한 공개 PTB-XL 예시입니다. 빨간 표시는 기존 검출 위치, 녹색 표시는 기준 위치입니다. 개별 MIMIC·EchoNext 파형은 공개하지 않습니다.

</details>

### 2. 분할을 바꾼 뒤의 진단 성능

동일한 MIMIC 분할·학습 예산으로 사전학습한 백본을 **30에폭에서 고정**하고 선형 분류기만 학습했습니다. AUROC는 높을수록 좋습니다. 아래는 분류기 난수 초기값 3개의 점수 평균입니다.

| 평가 과제 | 라벨 100% · 기존 A0 | 라벨 100% · 개선 v2 | 라벨 1% · 기존 A0 | 라벨 1% · 개선 v2 |
|---|---:|---:|---:|---:|
| PTB-XL · 진단 대분류 | 0.875 | 0.887 | 0.767 | 0.799 |
| PTB-XL · 진단 세부 분류 | 0.871 | 0.892 | 0.670 | 0.720 |
| PTB-XL · 파형 모양 | 0.801 | 0.813 | 0.613 | 0.645 |
| PTB-XL · 리듬 | 0.880 | 0.887 | 0.626 | 0.702 |
| CPSC2018 | 0.774 | 0.902 | 0.594 | 0.710 |
| CSN | 0.890 | 0.908 | 0.716 | 0.704 |

라벨 100%에서는 **6개 과제 모두 점 추정치가 높았고, 4개 과제의 차이 구간 하한이 0보다 컸습니다.** 라벨 1%의 CSN에서는 개선되지 않았습니다. 양성 10건 이상·음성 사례가 있는 평가 라벨을 사용했습니다. 신뢰구간은 세 초기값의 예측 확률을 먼저 평균한 뒤 두 모델에 같은 표본을 2,000회 재추출해 구했습니다. **PTB-XL은 환자 단위, CPSC2018·CSN은 기록 단위**입니다. 표의 평균 점수와 이 확률 평균 기반 차이는 다른 집계량입니다. [차이·95% 구간과 분모](docs/results/diagnostic_performance.csv)

### 3. 학습 전에도 임상 정보가 보이는가

![기존·개선 분할에서 무작위 가중치와 사전학습 모델의 임상 접근성 상관 AUC 비교 및 환자 신뢰구간](docs/assets/clinical-accessibility.svg)

개선된 분할은 무작위 가중치에서도 상관 AUC가 **0.302 → 0.385**로 높았습니다. 개선 분할의 사전학습 전후 값은 **0.385 → 0.383**으로 차이를 확인하지 못했습니다. 입력 설계 자체가 임상 정보의 접근성에 영향을 줄 수 있음을 보여줍니다.

이 지표는 임상 측정값이 모델 특징 하나에서 **얼마나 잘 판독되는지**를 나타냅니다. 진단 AUROC와 다른 지표이며, 모델이 진단할 때 그 정보를 실제로 사용한다는 인과적 증거는 아닙니다. [평가 정의·한계](docs/methods.md) · [4개 모델의 값과 환자 95% 구간](docs/results/clinical_accessibility.csv)

## 소스코드와 실행

| 목적 | 주요 소스 |
|---|---|
| 박동 분할·기저선 보정 | [QRSTokenizer.py](HeartLang/QRSTokenizer.py), [a0prime_tokenizer.py](HeartLang/a0prime_tokenizer.py) |
| 교사·백본 학습 및 선형 평가 | [HeartLang 실행 안내](HeartLang/README.md), [조건을 맞춘 실행기](HeartLang/scripts/a0prime/experiment.py) |
| 공식 임상 해석 가능성 평가 | [InterpBench 어댑터·실행 안내](HeartLang/scripts/interpbench/README.md) |
| 임상 8축과 기존 VQ의 세 모델 비교 | [8축 실험 실행 안내](experiments/heartlang-matched-three/README.md) |
| 데이터 없이 결과 그림 재생성 | [render_demo.py](scripts/render_demo.py) |

**가벼운 결과 데모 실행** — Python 3.10 이상에서:

```bash
python -m pip install -r requirements.txt
python scripts/render_demo.py
```

기존 집계 CSV에서 위 두 SVG를 다시 만듭니다. 새 학습·추론 결과를 생성하지 않습니다. 전체 모델 학습에는 사용 권한이 있는 데이터, 별도 가중치와 GPU 환경이 필요합니다. [재현 환경과 입력 준비](docs/reproduction.md)

```text
HeartLang/                            박동 분할·학습·임상 평가 구현
experiments/heartlang-matched-three/  후속 8축 모델 및 고정한 참조 소스
scripts/render_demo.py               집계 결과 데모 생성
docs/assets/                        발표 예시와 핵심 그림
docs/results/                       작은 집계 CSV와 출처
```

## 개발 이력

세 개발 흐름의 **원래 커밋을 유지해 병합**했습니다. 제출용 정리에서 과거 탐색 실험과 대량 로그를 최신 파일 목록에서 제외했으며, 개발 과정은 Git 이력에 남아 있습니다. 외부 HeartLang 원본의 더 오래된 커밋도 포함하므로 저장소 최초 커밋 날짜가 본 프로젝트 시작일을 뜻하지는 않습니다.

- [박동 분할 v2 구현](https://github.com/dmsrkd2/ecg-tokenizer/commit/1b1daa0)
- [30에폭 진단 성능 비교](https://github.com/dmsrkd2/ecg-tokenizer/commit/8046a2f)
- [공식 InterpBench 평가·분석](https://github.com/dmsrkd2/ecg-tokenizer/commit/d5bc5e3)
- [후속 8축 비교 구현](https://github.com/dmsrkd2/ecg-tokenizer/commit/629e9e2)
- [전체 커밋 이력](https://github.com/dmsrkd2/ecg-tokenizer/commits/main/)

## 데이터와 출처

원 데이터, 개별 기록 목록·예측, 캐시, 학습 가중치, 인증 정보는 제출용 최신 파일에 포함하지 않습니다. 공개 데모는 검토한 집계와 발표자료의 예시만 사용합니다. 이 결과물은 연구용 중간 산출물이며 의료 진단 서비스가 아닙니다.

HeartLang과 ECG-InterpBench를 기반으로 개발했습니다. 외부 코드의 출처·기존 라이선스와 데이터 준비 정보는 [THIRD_PARTY.md](THIRD_PARTY.md)에 정리했습니다. [결과 출처·원 집계 해시](docs/results/provenance.json)
