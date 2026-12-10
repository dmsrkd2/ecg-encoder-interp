# 공식 ECG-InterpBench 연결

[결과 데모](../../../README.md) · [평가 정의](../../../docs/methods.md) · [재현 범위](../../../docs/reproduction.md)

고정된 HeartLang A0·v2 백본과 같은 구조의 무작위 모델을 공식 임상 개념 49개로 비교했다. 층 5개×SAE 폭 5개×SAE 초기값 3개, 모델당75셀을 모두 사용했다. 완료된 집계만 공개하며 원 파형·특징·체크포인트는 포함하지 않는다.

공식 저장소는 `https://github.com/JayDuan123/2027-kdd-ECG-InterpBench`, 고정 커밋은 `de4e19d9ee8786eadef9d6530a01d585f933e8fc`다. 모델별 최고 층·폭을 선택하지 않는다. 이 점수는 임상 측정값 접근성이며 진단 AUROC와 다르다.

## 코드

| 단계 | 진입점 |
|---|---|
| 공식 manifest·등록 | `manifest.py`, `preregister.py`, `amend.py`, `policy.py` |
| 전처리·층별 기록 평균 | `adapter.py` |
| 공식 SAE 학습 호출 | `grid.py`, `resume_run.py` |
| 환자 재추출·감사 | `postprocess.py` |
| 전체 격자 요약·그림 | `summarize_all.py`, `report.py`, `report_amended.py`, `plots_amended.py` |
| 원 모델·입력 연결 | `../interp/model_io.py`, `weights.py`, `prepare.py` |

별도 환경에서 이 디렉터리의 `requirements.txt`와 공식 저장소를 준비한다. 원 코드의 `np.trapz`와 호환되는 NumPy2.3.5를 고정했다.

```bash
export IB_ROOT="$PWD/outputs/heartlang-interpbench"
python -m venv "$IB_ROOT/venv"
"$IB_ROOT/venv/bin/python" -m pip install -r HeartLang/scripts/interpbench/requirements.txt
git clone https://github.com/JayDuan123/2027-kdd-ECG-InterpBench "$IB_ROOT/interpbench"
git -C "$IB_ROOT/interpbench" checkout --detach de4e19d9ee8786eadef9d6530a01d585f933e8fc
"$IB_ROOT/venv/bin/python" -m pip install -e "$IB_ROOT/interpbench" -c HeartLang/scripts/interpbench/requirements.txt
```

위 명령은 환경 준비용이다. 실제 실행은 PTB-XL·PTB-XL+ 원자료, 고정한 네 모델 가중치, 공식 기록 순서, 전처리 캐시와 등록 JSON을 별도로 준비해야 한다. 예전 완료 폴더나 그 실행 설정·해시는 덮어쓰지 않는다. 기존 `../interp/`의 준비 도구는 입력·가중치 연결에만 재사용하고, 이전 토큰 SAE 결과를 현재 지표에 섞지 않는다.
