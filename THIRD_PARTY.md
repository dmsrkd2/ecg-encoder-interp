# 외부 코드와 데이터 출처

프로젝트에서 개발한 박동 분할, 평가 연결 코드와 외부 원본을 구분한다. 프로젝트 전체를 단일 MIT 라이선스로 새로 지정하지 않는다. 포함된 외부 소스의 기존 저작권, 라이선스를 유지한다.

| 구성요소 | 원본, 고정 버전 | 보존한 라이선스 |
|---|---|---|
| HeartLang | [PKUDigitalHealth/HeartLang](https://github.com/PKUDigitalHealth/HeartLang), 원본 `a08afd8117e813fee212a1ac283db4a7140a4669` | [MIT](HeartLang/LICENCE) |
| PTB-XL benchmark 라벨 집계 | [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa` | [GPLv3 원문](HeartLang/datasets/dataset_preprocess/PTBXL/ecg_ptbxl_benchmarking/LICENSE) |
| 공식 ECG-InterpBench | [JayDuan123/2027-kdd-ECG-InterpBench](https://github.com/JayDuan123/2027-kdd-ECG-InterpBench), `de4e19d9ee8786eadef9d6530a01d585f933e8fc` | 원 저장소를 별도 준비; 원 소스 전체는 동봉하지 않음 |
| 8축 실험의 참조 HeartLang | [고정 소스 검증기](experiments/heartlang-matched-three/reference/verify.py); `70a732c`와 `004dc90` | 두 사본의 기존 LICENCE와 benchmark LICENSE 유지 |
| MERL의 CPSC2018, CSN 분할 | [MERL-ICML2024](https://github.com/cheliu-computation/MERL-ICML2024/tree/2a38649285e16eff75b69aeb64f2366b380c1a9e), `2a38649285e16eff75b69aeb64f2366b380c1a9e` | 분할 CSV 행은 최신 제출 파일에서 제외 |

## 데이터

PTB-XL v1.0.3, PTB-XL+, CPSC2018, CSN, MIMIC-IV-ECG를 사용했다. 데이터셋별 배포 조건과 접근 절차를 따른다. 연결 임상 데이터나 판독문에 대한 접근 권한을 ECG 접근 권한과 동일하게 취급하지 않는다. 원 파형, 개별 라벨, 캐시, 개별 예측, 학습 가중치는 이번 공개 최신 파일에 포함하지 않는다.

- [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) | [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/)
- [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/1.0/) | [CSN](https://physionet.org/content/ecg-arrhythmia/1.0.0/)

## 발표자료 이미지

`docs/assets/beat-tokenization.png`는 팀 최종 발표자료의 설명용 개념도이며 실제 환자 기록이 아니다. `ecg-example.png`는 같은 발표자료에 사용한 공개 PTB-XL 파형 예시다. 두 이미지는 PPT 내부의 기존 이미지를 수정 없이 추출했다. 전체 PPT와 학번은 게시하지 않는다. 나머지 두 SVG는 기존 집계 CSV에서 생성한 프로젝트 결과 그림이다. 출처 해시는 [결과 provenance](docs/results/provenance.json)에 있다.
