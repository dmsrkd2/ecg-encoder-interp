# HeartLang 세 모델 비교

세 모델은 같은 순서의 MIMIC-IV-ECG 720,031건(155,319명)에서 교사를 100에포크, 백본을 30에포크 학습한다. 유효 배치 크기는 512다. 백본이 예측하는 값과 입력에 적용하는 마스크가 모델마다 다르다.

| 모델 | 실행 이름 | 교사 | 백본 학습 목표 |
|---|---|---|---|
| A0′ v2 | `vq_v2` | A0′ v2 패치에서 해당 박동 구간의 파형을 복원하는 VQ-HBR | 해당 박동 구간만 남긴 입력에서 가린 패치의 VQ 코드 예측(8,192종) |
| 8축 | `axes_a0` | 기존 A0 패치의 파형을 복원하고 같은 박동에서 측정한 8개 값 학습 | 가린 패치에서 고정된 교사의 8개 출력 예측 |
| A0′ v2 입력 + 8축 | `axes_v2` | A0′ v2 박동 구간의 파형을 복원하고 v2 박동에서 측정한 8개 값 학습 | 해당 박동 구간만 남긴 입력에서 가린 패치의 교사 출력 예측 |

8축은 RR 간격, P·QRS·T 전기축, P 지속시간, PR 분절, QRS 지속시간, JT 간격이다. [실험 설정](configs/protocol.json)과 [8축 스케일링](configs/axes_profile.json)에 순서와 설정값이 있다.

## 코드 위치

- [A0′ v2 학습](axis_vq/matched_v2.py)은 [원래 HeartLang 학습 코드](reference/a0prime_v2/)를 호출한다. [8축과 v2 입력 + 8축 학습](axis_vq/matched_axes_train.py)은 두 입력 방식에 같은 8축 교사와 마스킹 학습 절차를 적용한다.
- [A0 타깃](axis_vq/direct8_prepare.py)과 [v2 타깃](axis_vq/shared_full8_data.py)은 각 토크나이저가 찾은 박동에서 파형을 측정한다. [전체 코호트 목록 생성](axis_vq/direct8_full_manifest.py)은 기존 보정용 목록과 전체 학습 목록의 대응을 확인한다.
- [선형 평가](axis_vq/matched_three_eval.py)는 고정한 백본에 분류기를 학습한다. PTB-XL 4개 과제, CPSC2018, CSN에 라벨 비율 100%·10%·1%와 시드 0·1·2를 적용한다. [비교 코드](axis_vq/matched_three_eval_compare.py)는 세 시드의 예측 확률을 평균한 뒤 macro-AUROC 차이를 구한다. 95% 구간은 세 모델에 같은 표본을 적용해 2,000번 재표집한다. PTB-XL은 환자, 나머지 두 데이터셋은 기록 단위다.
- [작업 스케줄러](axis_vq/matched_three_run.py)가 학습과 평가 순서를 관리한다. [상태 출력](axis_vq/matched_three_status.py)은 실행 폴더에 `results.md`를 쓴다.

## 실행 환경과 입력

Linux, Python 3.9.25와 CUDA 지원 PyTorch 2.3.0을 사용했다. 이 디렉터리의 [의존성 목록](requirements.txt)을 사용한다. 스케줄러는 `tmux`, `nvidia-smi`와 GPU 번호 0 또는 1을 사용한다.

`HEARTLANG_DATA`에는 접근 권한이 있는 로컬 데이터 디렉터리의 절대 경로를 지정한다. 실행에는 아래 자료가 필요하다.

| 위치 | 내용 |
|---|---|
| `$HEARTLANG_DATA/phase2/` | A0와 A0′ v2의 MIMIC·다운스트림 캐시, 고정 학습·평가 목록, 두 입력 방식의 기존 epoch-30 선형 평가 설정 |
| `$HEARTLANG_DATA/continuous-a0/axes8-direct-full-v1/` | 순서를 고정한 `backbone.csv`, `manifests.json`, `axes_profile.json`, A0 측정값과 완료 기록을 담은 `targets/` |
| `$MATCHED_RUN/v2-targets/` | v2 박동에서 다시 구한 8축 측정값과 완료 기록 |
| `$HEARTLANG_DATA/../PTB-XL/ptbxl_database.csv` | 최종 비교에서 환자별 재표집에 사용하는 PTB-XL 메타데이터 |

패키지에는 학습 코드와 집계 설정을 담았다. 원자료, 개별 기록 목록, 캐시, 체크포인트는 각 실행 환경에서 준비한다. 원자료로 다운스트림 캐시부터 다시 만들려면 CPSC2018·CSN의 원래 학습·검증·시험 분할 CSV도 준비한다. 기존 선형 평가 설정에 저장된 캐시 경로는 같은 캐시를 가리켜야 한다. 데이터 경로가 달라진 경우 기존 경로와 새 경로를 연결해야 한다.

## 실행 순서

저장소 루트에서 다음과 같이 실험 디렉터리로 이동한다. `MATCHED_RUN`은 새 실행 전용 경로로 정한다. 원래 실행 경로와 코드 해시는 체크포인트 재개 검사에 사용된다.

```bash
cd experiments/heartlang-matched-three
export HEARTLANG_DATA=/path/to/heartlang-reproduction
export MATCHED_RUN="$HEARTLANG_DATA/matched-three-new-run"
python reference/verify.py
mkdir -p "$MATCHED_RUN"
cp -n configs/protocol.json "$MATCHED_RUN/protocol.json"
```

준비된 전체 코호트 목록과 캐시에서 v2 타깃을 만드는 명령이다. `MIMIC_ARCHIVE`에는 로컬 MIMIC-IV-ECG ZIP 파일의 경로를 지정한다. 이미 해당 실행에 맞는 타깃과 완료 기록이 있으면 스모크 학습부터 시작한다.

```bash
base="$HEARTLANG_DATA/continuous-a0/axes8-direct-full-v1"
python -m axis_vq.shared_full8_data \
  --manifest "$base/backbone.csv" --cache "$HEARTLANG_DATA/phase2/caches/full/MIMIC-IV_QRS_A0prime_v2" \
  --reference-repo reference/a0prime_v2 --archive "$MIMIC_ARCHIVE" --out "$MATCHED_RUN/v2-targets"
```

스케줄러는 각 모델의 교사와 백본 스모크 실행이 끝났다는 기록을 확인한다. 아래 명령은 실제 학습을 시작한다.

```bash
for stage in teacher backbone; do
  python -m axis_vq.matched_v2 --run "$MATCHED_RUN" --stage "$stage" --smoke
  bash axis_vq/matched_axes_run.sh axes_a0 "$stage" smoke
  bash axis_vq/matched_axes_run.sh axes_v2 "$stage" smoke
done
python -m axis_vq.matched_three_run --gpu 0
```

두 번째 워커를 쓰려면 같은 환경의 다른 터미널에서 `python -m axis_vq.matched_three_run --gpu 1`을 실행한다. 상태 파일은 별도 터미널에서 `python -m axis_vq.matched_three_status`로 갱신한다.

## 소스 버전

8축 코드는 `HeartLang-axis-vqhbr`의 `f75229e` 작업 트리에서 실제 사용한 로컬 파일을 포함한다. VQ 학습은 `70a732c`, 선형 평가는 `004dc90`의 소스를 사용한다. `reference/verify.py`는 두 참조 디렉터리를 원래 Git 파일 해시와 대조한다. 이 브랜치에서는 실행 경로와 Python 인터프리터를 지정할 수 있다. VQ 학습은 기존 단계별 설정이 있으면 그 파일을 읽고, 없는 경우 같은 인수를 담은 `configs/vq_teacher.json`과 `configs/vq_backbone.json`을 사용한다.
