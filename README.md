# ECG 토크나이저 비교 연구

ECG를 Transformer에 넣기 전에 어떻게 나누고 벡터로 바꾸는지가 진단 정보에 미치는 영향을 연구한다. [실험 결과](RESULTS.md) → [실험별 방법·결과](reports/README.md) 순서로 읽으면 된다.

보고서·집계표·로컬 출력·체크포인트·과거 설정과 코드는 실험 이름으로 묶었다. 날짜별 보고서, 실행 실패·중단·중복 재현, 인수인계, 다운로드·전송 기록은 제거했다. 정상 완료된 음성 결과는 짧게 보존하고 이후 해석에 필요한 문제는 [ISSUES](docs/ISSUES.md)에 남겼다. 원 데이터는 이동하거나 삭제하지 않았다. 이전 원문·재현 이력은 Git 이력에 있다.

| 위치 | 내용 |
|---|---|
| `reports/` | 실험별 목적·방법·결과·단서 |
| `reports/artifacts/<실험>/` | Git에 포함하는 검토된 집계 CSV·그림과 SHA256 manifest |
| `outputs/<실험>/`, `checkpoints/<실험>/` | 로컬 예측·재표본·캐시·가중치; Git 제외 |
| `docs/EVALUATION.md`, `docs/ISSUES.md` | 평가 방식과 향후 참고할 문제 |
| `docs/LITERATURE*.md` | 문헌 및 비교 방법론 |
| `src/`, `scripts/`, `configs/main/` | 현재 개발 경로 |
| `archive/scripts/<실험>/`, `archive/configs/<실험>/` | 과거 방법 구현·원 설정; 실행 지원 범위는 archive 안내 참조 |

## 개발 실행

기존 로컬 데이터·캐시·CUDA 환경이 필요하다. 의존성은 `requirements.txt`, 현재 환경은 `.envs/session02`다. 환경 이름은 패키지 경로를 보존하기 위해 유지했다. GPU·메모리·디스크 규칙은 프로젝트 규칙를 따른다.

```bash
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg.json --check
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg.json
.envs/session02/bin/python scripts/run.py --config configs/main/hlseg_rri.json
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .envs/session02/bin/python -m unittest discover -s tests
```

실행은 folds 1–8 학습→fold 9 최고 AUROC 선택→CSN 개발 평가다. 자동 기준 주석을 쓰는 ref 대조는 PTB까지만 평가한다. 새 결과는 조건에 따라 `outputs/{beat-keyframe,beat-intervals,state-space}/development/`, 가중치는 같은 실험의 `checkpoints/.../development/`에 저장한다. 기존 완료 결과를 덮어쓰지 않는다. 준비 캐시는 `outputs/beat-keyframe/{fixed-window,external,heartlang}/`와 `outputs/beat-intervals/`, `outputs/state-space/dynamics/`에 있다.

`scripts/report.py --baseline ... --condition ... --weights ... --output ...`은 예측의 ID·라벨 순서를 검사하고 동일 재표본 가중치의 paired AUROC 차이를 집계한다. weights NPZ의 `ids`, `weights`는 평가기록과 순서가 같아야 한다. 과거 전체 bootstrap 파일의 키는 [평가 안내](docs/EVALUATION.md)를 참고한다. 학습을 다시 실행하지 않고 집계한다.

개발에서 PTB fold10/CPSC/EchoNext에 접근하지 않는다. CSN은 개발 자료이며 ST-MEM 사전학습에 포함됐다. 과거 테스트 노출은 삭제 후에도 사라지지 않으며 [이슈와 감사 집계](docs/ISSUES.md)에 남겼다. 이전 provenance의 경로·소스 hash는 실행 당시 값으로 보존했고 현재 위치는 `docs/storage-paths.json`으로 대응한다. 데이터·가중치·기록별 예측은 Git에 넣지 않는다.
