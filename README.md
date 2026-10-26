# ECG 토크나이저 비교 연구

ECG를 Transformer에 넣기 전에 어떻게 나누고 벡터로 바꾸는지가 진단 정보에 미치는 영향을 비교한다. 처음 읽는 동료는 아래 표 → [핵심 결과와 수치](RESULTS.md) → [세션 보고서 색인](reports/README.md) 순서로 보면 된다.

R-R은 연속한 R파 사이 구간이다. HeartLang 분할(`hlseg`)은 R파 주변 박동을 잘라 중앙 정렬하는 방식이다. 간격 임베딩(`rri`)은 박동 사이 시간 간격을 별도 벡터로 제공한다. fold 9는 PTB-XL 모델 선택용 검증 집합이고, 공통 18라벨은 PTB와 개발용 CSN에서 함께 평가하도록 고정한 진단 라벨이다.

## 핵심 결과

| ID | 결과 | 상태 | 근거 세션  핵심 AUROC 수치 |
|---|---|---|---|---|
| R1 | 기록 정규화의 LVH 손실과 G/Rel 주입 회복 | 확인 | 02·04·06  LVH +0.06684 (고정 패치, seed 20261021) |
| R2 | 박동 분할 트레이드오프와 명시적 간격 정보 | 예비 | 11·12  간격 주입 CSN +0.02815 (HL 대비) |
| R3 | 평균 지표가 리듬 손실을 가릴 수 있음: Median-beat | 재검토 중 | 07 재집계  median 전체 0.880346; 리듬 재집계 확인 필요 |
| R4 | 검출기 차이의 영향이 작음 | 예비 | 09  RR nk2/ref/xqrs1: 0.89807/0.89715/0.89478 |
| R5 | 사전학습 영향과 공통 사전학습 파이프라인 | 예비 | 07·08  원 ST-MEM 0.923524; RR 이식 0.866023 |
| R6 | 같은 HeartLang 인코더에서 연속 > 이산 | 예비 | 05  연속−이산 PTB +0.03953, CSN +0.05673 |
| N1 | 음성 결과: 키프레임 바꿔 넣기 | 예비 | 09–11  HL keyframe−원박동 PTB −0.01371 |
| N2 | 음성 결과: 선형 상태공간과 사전학습 | 예비 | 12·13  SSM v2−HL PTB −0.01429 |

## 빠른 재현

연구실의 기존 데이터·전처리 캐시와 CUDA 환경이 필요하다. 새 clone만으로 데이터가 내려받아지지 않는다. Python 의존성은 `requirements.txt`, 기존 실행 환경은 `.envs/session02`다. GPU 유휴 상태와 디스크 여유 15GB 이상을 확인하고 실행한다.

```bash
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg.json --check
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg.json
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg_rri.json
.envs/session02/bin/python scripts/report.py --reproduction --output outputs/session14/reproduction.csv
.envs/session02/bin/python -m unittest discover -s tests
```

`run.py`는 folds 1–8 학습 → 매 epoch fold 9 평가 및 최고 AUROC 체크포인트 선택 → 선택 모델의 CSN 개발 평가를 실행한다. seed는 설정 파일에서 지정한다. fold 10/CPSC/EchoNext 설정은 데이터 접근 전에 거절한다. 30 epoch·batch 32·공통 백본 및 세션12 최적화 조건을 유지한다. 기존 실행은 덮어쓰지 않으며, 출력은 `outputs/session14`, 가중치는 `checkpoints/session14`다. 새 seed는 설정을 복사해 변경한다.

전처리 캐시는 `outputs/session09`(PTB RR·고정창), `session10`(CSN), `session11`(HeartLang), `session12`(간격·SSM)를 사용한다. 준비 절차와 원 설정은 `archive/scripts/session09`–`session12`, `archive/configs/`에 보존했다. 캐시가 없으면 새 실행은 실패한다. 과거 준비 스크립트 전체를 무조건 실행하지 말고 해당 보고서의 개발용 준비 단계만 확인한다.

`src/tokenizers/registry.py`는 모든 유지 분할·간격·키프레임·SSM을 공통 `TokenBatch(tokens, padding_mask, metadata)` 슬롯으로 연결한다. `src/pretrain/run.py`는 세션08 공통 사전학습 파이프라인이다. 과거 R1/R3/R5/R6의 원 평가 설정은 [설정 안내](configs/main/README.md)에 연결해 두었다. 과거 테스트 결과 재현은 현재 개발용 진입점에서 허용하지 않는다.

`report.py`는 재현 비교 외에 `--baseline`, `--condition`, `--weights`, `--groups`, `--output`으로 라벨 그룹과 paired bootstrap을 집계한다. 두 예측 NPZ의 라벨·기록 순서가 같아야 한다. 가중치 NPZ는 `ids`와 `weights`를 가지며 PTB는 환자, CSN은 기존 동일신호 cluster 단위의 동일 재표본화를 두 모델에 적용한다. 그룹 JSON은 그룹명→라벨 목록이다. 기존 CI와 비교할 때는 원 재표본 가중치·적격 라벨을 유지한다.

## 저장소와 데이터 정책

- `RESULTS.md`: R1–R6, N1–N2의 결론·수치·단서. `docs/`: 의사결정·실험 이력·문헌·감사·제외 이유.
- `configs/main/`, `src/`, `scripts/`: 현재 개발 실행. `reports/`: 세션 보고서와 검수 산출물.
- `archive/`: 세션별 일회성 코드·설정·제외 구현. 과거 진입점은 보관용, 실행 보장 안 함. Python import 호환 경로를 제공한다.
- `data/`, `checkpoints/`, `outputs/`는 로컬에만 두며 git에 넣지 않는다. 통합 과정에서 이동하거나 삭제하지 않는다.
- PTB fold 10/CPSC/EchoNext는 개발 중 접근하지 않는다. 과거 사용 이력은 [감사](docs/audit_2026-10-22.md)에 남아 있다. CSN은 개발용 외부 데이터다.
- 보존 태그는 `archive/pre-consolidation-2026-10-26`, 통합 브랜치는 `consolidate`다. push는 연구팀이 수행한다.
