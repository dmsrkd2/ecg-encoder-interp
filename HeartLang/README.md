# 박동 분할과 HeartLang 학습

[프로젝트 소개, 결과 데모](../README.md) | [입력과 실행 환경](../docs/reproduction.md)

원 HeartLang 구조를 유지하고 입력 토큰화의 변경을 비교한 코드다. `A0`는 기존 분할, `A0prime_v2`는 12리드 검출, 박동별 기저선 보정과 자기 박동 구간 마스킹을 적용한 분할이다.

| 단계 | 소스 |
|---|---|
| 검출, 분할 | `QRSTokenizer.py`, `a0prime_tokenizer.py` |
| 원자료 전처리 | `scripts/a0prime/datasets_io.py`, `prepare_downstream_npy.py` |
| 고정 분할, 캐시 | `scripts/phase2/`, `scripts/a0prime/cache_mimic.py` |
| 교사, 백본, 선형 평가 | `scripts/a0prime/experiment.py`, 루트의 `run_*.py`, `engine_for_*.py` |
| 공식 임상 해석 가능성 | [scripts/interpbench](scripts/interpbench/README.md) |

의존성과 데이터가 준비된 환경에서 이 디렉터리를 작업 경로로 사용한다.

```bash
python scripts/a0prime/experiment.py --help
python scripts/a0prime/prepare_downstream_npy.py --help
```

실제 실행에는 `configs/paths.yaml`의 로컬 경로, 원자료, 원 분할, 캐시가 필요하다. 위 코드로 학습한 두 분할 모델의 교사는 100에포크, 백본은 200에포크 학습률 일정에서 30에포크 체크포인트를 사용했다. 두 모델의 기존 세 시드 결과는 [평가 방법](../docs/methods.md)에, 시드 0을 사용한 두 기준 모델과 두 8축 모델의 비교는 [8축 실험 안내](../experiments/heartlang-matched-three/README.md)에 있다.

`tests/`에는 합성 신호와 수치 규칙 검증, 원 데이터가 있을 때만 실행하는 검증이 함께 있다. 원 데이터 전체를 공개하거나 자동으로 내려받지 않는다. 외부 원본의 MIT 라이선스는 [LICENCE](LICENCE)에 유지한다.
