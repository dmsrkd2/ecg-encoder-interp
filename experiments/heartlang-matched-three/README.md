# HeartLang 네 모델 비교

이 문서에서 `A0`는 기존 분할(HeartLang의 원래 박동 분할), `A0′v2`(`v2`)는 개선 분할을 뜻한다. 코드와 설정 이름에 맞춰 이 표기를 그대로 쓴다.

A0와 A0′v2의 기존 VQ 모델, A0 입력과 A0′v2 입력으로 각각 학습한 8축 모델을 비교했다. 네 모델 모두 MIMIC-IV-ECG 검증 분할 80,004건에서 교사를 100에포크 학습했다. 백본은 훈련 분할 720,031건에서 200에포크용 학습률 일정을 적용한 30에포크 체크포인트다. 선형 분류기 시드는 0이다. [과제별 점수 CSV](../../docs/results/paper8_comparison.csv) | [평가 지표 정의](../../docs/methods.md)

| 모델 | 교사 입력과 학습 목표 | 백본이 가린 단어에서 예측하는 값 |
|---|---|---|
| A0 | A0 패치의 파형 복원과 벡터 양자화 | VQ 코드 |
| A0′v2 | 이웃 파형을 포함한 v2 패치, 자기 박동 구간의 파형 복원과 벡터 양자화 | VQ 코드 |
| 8축 | A0 패치의 파형 복원과 박동별 8축 지도학습 | 고정 교사의 연속형 8축 |
| v2+8축 | 이웃 파형을 포함한 v2 패치, 자기 박동 구간의 파형 복원과 박동별 8축 지도학습 | 고정 교사의 연속형 8축 |

두 토크나이저 모두 12리드 파형을 사용한다. A0는 첫 리드에서 QRS를 검출하고, v2는 품질 기준을 통과한 여러 리드의 신호를 합쳐 QRS를 검출한다. v2는 리드별, 박동별 기저선을 보정한다. v2 교사는 이웃 파형도 볼 수 있고, 학생 백본은 자기 박동 구간만 입력받는다. 8축은 RR 간격, P, QRS, T 전기축, P 지속시간, PR 분절, QRS 지속시간, JT 간격이다. 각 실험의 검출 위치에서 원파형을 측정하며, 두 8축 모델은 A0 교사용 80,004건에서 구한 같은 정규화 값을 사용한다.

## 실행 환경과 준비물

Python 3.9, CUDA PyTorch 2.3과 [의존성 목록](requirements.txt)을 사용했다. 아래 환경 변수는 사용자 환경에 맞게 설정한다. 실행별 산출물은 저장소 밖의 쓰기 가능한 디렉터리에 둔다.

```bash
cd experiments/heartlang-matched-three
export HEARTLANG_DATA=/path/to/heartlang-reproduction
export MIMIC_ECG_ARCHIVE=/path/to/mimic-iv-ecg-1.0.zip
export HEARTLANG_PYTHON="$(command -v python)"
export A0_RUN=/path/to/new-runs/paper8-a0
export V2_RUN=/path/to/new-runs/paper8-v2
export COMPARISON=/path/to/new-runs/seed0-comparison
python reference/verify.py
```

| 로컬 입력 | 쓰임 |
|---|---|
| 원본 MIMIC ECG ZIP과 `$HEARTLANG_DATA/phase2/manifests/mimic/full_{val,train}.csv` | 교사, 백본 분할 및 파형 행 대조 |
| `$HEARTLANG_DATA/phase2/caches/full/{MIMIC-IV_QRS,MIMIC-IV_QRS_A0prime_v2}/` | 두 토크나이저의 MIMIC 캐시 8개 샤드. v2에는 박동 위치와 소유 마스크가 필요하다. |
| `$HEARTLANG_DATA/phase2/caches/`, `phase2/manifests/lp/` | 다운스트림 6개 과제의 입력과 고정된 훈련, 검증, 시험 목록 |
| 원래 Phase 2의 `results/full_ep30_A0_none/`, `results/full_ep30_A0prime_v2_own/` 및 참조 체크포인트 | 기존 VQ 두 모델의 선형 평가 설정, 완료 기록, 시드 0 시험 예측을 재사용한다. |

기존 실행 자료를 옮겼다면 저장된 평가 설정의 절대 경로에서 같은 캐시와 체크포인트를 읽을 수 있어야 한다. 새 학습은 빈 실행 디렉터리에서 시작한다. 학습 재개 시에는 체크포인트에 기록된 코드와 입력의 해시를 대조한다.

## 8축 학습

두 실행을 먼저 초기화한다. 각 실행의 `protocol.json`에는 토크나이저, 분할별 기록 수와 목록 해시, 에포크 예산을 저장한다.

```bash
python -m axis_vq.paper8_init \
  --data-root "$HEARTLANG_DATA" --a0-run "$A0_RUN" --v2-run "$V2_RUN"
```

아래는 전체 학습 전에 실제 기록 16건으로 타깃 생성과 교사→백본 인계를 점검하는 명령이다. 스모크 체크포인트는 실행별 `smoke/`에 저장한다.

```bash
python -m axis_vq.paper8_data --run "$A0_RUN" --data-root "$HEARTLANG_DATA" \
  --archive "$MIMIC_ECG_ARCHIVE" --smoke-only
python -m axis_vq.paper8_v2_data --run "$V2_RUN" --a0-run "$A0_RUN" \
  --data-root "$HEARTLANG_DATA" --archive "$MIMIC_ECG_ARCHIVE" --smoke-only
for run in "$A0_RUN" "$V2_RUN"; do
  for stage in teacher backbone; do
    python -m axis_vq.paper8_train "$stage" --run "$run" --data-root "$HEARTLANG_DATA" \
      --budget smoke --device cpu --workers 0 || exit 1
  done
done
```

전체 학습은 같은 환경을 설정한 터미널 두 개에서 다음 명령을 각각 실행한다. 각 실행기는 타깃 준비, 교사 15,600스텝, 백본 42,180스텝을 순서대로 수행한다. 유효 배치는 512, 백본의 단어 마스킹 비율은 50%다.

```bash
# GPU 0
bash axis_vq/paper8_run.sh "$A0_RUN" 0
```

```bash
# GPU 1
bash axis_vq/paper8_run.sh "$V2_RUN" 1
```

## 시드 0 평가와 결과 집계

PTB-XL 진단 대분류, 세부분류, 파형, 리듬, CPSC2018, CSN에서 훈련 라벨 100%, 10%, 1% 조건을 평가한다. 각 8축 백본을 고정하고 선형 분류기를 조건별로 100에포크 학습해 검증 AUROC가 가장 높은 체크포인트로 시험 세트를 평가한다. 각 모델당 18회다.

아래 두 명령은 학습 실행기를 시작한 후 별도 터미널에서 각각 실행한다. 실행기는 이전 Phase 2 평가와 설정 및 분할이 일치하는지 점검하고, 해당 백본의 완료 기록이 생기면 평가를 시작한다. 양쪽 평가가 끝나면 A0 측 실행기가 네 모델의 결과를 집계한다.

```bash
bash axis_vq/paper8_eval_run.sh a0 "$A0_RUN" "$V2_RUN" "$COMPARISON"
```

```bash
bash axis_vq/paper8_eval_run.sh v2 "$A0_RUN" "$V2_RUN" "$COMPARISON"
```

두 8축 모델의 평가가 이미 끝났다면 다음 명령으로 체크포인트와 시험 예측을 검증하고 네 모델의 표를 다시 만들 수 있다. 집계에는 기존 VQ 두 모델의 시드 0 평가 기록도 필요하다.

```bash
for run in "$A0_RUN" "$V2_RUN"; do
  python -m axis_vq.paper8_eval verify --run "$run" --phase2-root "$HEARTLANG_DATA/phase2" || exit 1
done
python -m axis_vq.paper8_eval_compare --a0-run "$A0_RUN" --v2-run "$V2_RUN" \
  --phase2-root "$HEARTLANG_DATA/phase2" --output "$COMPARISON"
```

`comparison.md`는 시험 양성 10건 이상, 음성 1건 이상인 라벨의 macro-AUROC를 보여 준다. `comparison.csv`는 전체 라벨 기준도 포함한다. 네 모델은 같은 시험 기록과 라벨 순서로 대조한다.

