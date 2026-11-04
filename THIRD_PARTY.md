# 외부 저장소·공개 가중치 출처

확인일: 2026-10-22 (Asia/Seoul). 로컬 clone의 origin/HEAD, 기존 다운로드 기록, 원 README, 실제 파일 SHA256을 대조했다. 아래 **원본 사본과 가중치는 모두 git 제외**다. 데이터셋이나 가중치를 새로 내려받지 않았다.

## 외부 코드 저장소

| 구성요소 | 주소 | 로컬 HEAD commit | 받은 위치 |
|---|---|---|---|
| BIOT | [BIOT](https://github.com/ycq091044/BIOT.git) | `d138e32634e52ae9fa6ec98ac9c4087b14ca869a` | `data/BIOT/` |
| ECG-Byte | [ECG-Byte](https://github.com/willxxy/ECG-Byte.git) | `bfa165281d11d78413f270754f3a44a3c720a290` | `data/ECG-Byte/` |
| HeartLLM | [HeartLLM](https://github.com/yangjinning/HeartLLM.git) | `e580089aaac3d43ed1e8ce13ea7d6add424fcf5c` | `data/HeartLLM/` |
| HeartLang | [HeartLang](https://github.com/PKUDigitalHealth/HeartLang.git) | `a08afd8117e813fee212a1ac283db4a7140a4669` | `data/HeartLang/` |
| LaBraM | [LaBraM](https://github.com/935963004/LaBraM.git) | `c431221e6cfd23dbfa9950e0180682fb322b0548` | `data/LaBraM/` |
| PatchTST | [PatchTST](https://github.com/yuqinie98/PatchTST.git) | `204c21efe0b39603ad6e2ca640ef5896646ab1a9` | `data/PatchTST/` |
| ST-MEM | [ST-MEM](https://github.com/vuno/ST-MEM.git) | `311c6446894dee4126db8d2520024e9f62cf1616` | `data/ST-MEM/` |
| TOTEM | [TOTEM](https://github.com/SaberaTalukder/TOTEM.git) | `b6403d568cd9178b7c8931a1f302ec5db9d05a10` | `data/TOTEM/` |
| beat-synchronous-tokenizer | [beat-synchronous-tokenizer](https://github.com/muha-0/beat-synchronous-tokenizer.git) | `2207568e16d86c1b3db19a2c9016f3870f7f5add` | `data/beat-synchronous-tokenizer/` |
| ecg_ptbxl_benchmarking | [ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking.git) | `cdbf4e66d7e57d9b6a2657b6024716212b8d0afa` | `data/ecg_ptbxl_benchmarking/` |
| ecg_tokenizer | [ecg_tokenizer](https://github.com/LeeJarvis996/ecg_tokenizer.git) | `ce976cecaa27912fbba38c28fdda07abcc211b7d` | `data/ecg_tokenizer/` |
| encodec | [encodec](https://github.com/facebookresearch/encodec.git) | `0e2d0aed29362c8e8f52494baf3e6f99056b214f` | `data/encodec/` |

12개 clone의 추적 소스 수정은 없다. LaBraM/ecg_tokenizer에 남은 비추적 `__pycache__`도 제외한다. ST-MEM clone origin은 vuno이며 README의 과거 주소 bakqui와 구분한다. 저장소를 복원할 때 위 commit으로 checkout하고 최신 main을 자동 대체하지 않는다.

## Git clone 없이 받은 프로토콜 사본

| 구성요소 | 주소·내용 일치 commit | 받은 위치 | 검증 |
|---|---|---|---|
| cheliu-computation/MERL-ICML2024 | [고정 source](https://github.com/cheliu-computation/MERL-ICML2024/tree/2a38649285e16eff75b69aeb64f2366b380c1a9e) · `2a38649285e16eff75b69aeb64f2366b380c1a9e` | `data/protocol04/` | 받은 9개 파일의 git blob SHA1 전부 해당 commit tree와 일치 |
| physionetchallenges/evaluation-2021 | [고정 source](https://github.com/physionetchallenges/evaluation-2021/tree/e2a75fc01f729cb74cc4e853e054ce81e28381fc) · `e2a75fc01f729cb74cc4e853e054ce81e28381fc` | `data/protocol04/` | 받은 2개 파일의 git blob SHA1 전부 해당 commit tree와 일치 |

MERL은 README·finetune 코드/notebook·CSN/CPSC split CSV9개, Challenge는 SNOMED mapping CSV2개다. 처음에는 raw main URL로 받았고 그때의 HEAD는 기록하지 않았다. 위 hash는 **이번에 동일 내용을 확인한 복원 가능한 commit**이며 최초 다운로드 시점의 HEAD라고 주장하지 않는다. 분할 행과 매핑 원본 사본은 데이터/외부 사본에 해당하므로 제외한다.

## 별도 배포 공개 가중치·토크나이저

| 구성요소 | 배포 주소 | 가중치 revision | 받은 위치 | 크기(bytes) | SHA256 |
|---|---|---|---|---:|---|
| ST-MEM | [배포](https://drive.google.com/file/d/1E7J-A1HqWa2f08T6Sfk5uWk-_CFJhOYQ/view) | Drive: git revision unavailable | `checkpoints/tokenizer-comparison/small-backbone/st_mem_vit_base_encoder.pth` | 340,663,413 | `6f63d370fd1a2ccf2fbddd681571adf985eeae3f652973f0071342a39b7793d6` |
| HeartLang | [배포](https://huggingface.co/PKUDigitalHealth/HeartLang/resolve/b8118c1bc34a43cc2202b6d30267244ac7fc52c1/checkpoints/vqhbr/MIMIC-IV/checkpoint-100.pth) | b8118c1bc34a43cc2202b6d30267244ac7fc52c1 | `checkpoints/tokenizer-comparison/small-backbone/HeartLang_vqhbr.pth` | 291,691,311 | `c510f170c34cc134dcea61c92d11cd9d117dbe6d80c6662e72d3276011397490` |
| HeartLLM | [배포](https://drive.google.com/file/d/14G8MbTjaNsbrXW7lL9wYQ5dOaK80y-KL/view) | Drive: git revision unavailable | `checkpoints/tokenizer-comparison/small-backbone/HeartLLM_best.pt` | 16,705,364 | `dac8eb10ff1a99bb6788806b3015855f3b6ab75a5c67c6242de0844f229e37b5` |
| ECG-Byte | [배포](https://drive.google.com/file/d/1-xcF4ALcp_H_zVZg4ply-ksGx_bvc1v5/view) | Drive: git revision unavailable | `checkpoints/tokenizer-comparison/small-backbone/ECGByte_tokenizer_3500.pkl` | 215,241 | `4a7d20ca9c30b35f2a29d1744a92b2ec9c0038719a8cd38ac287b763221bf0cb` |
| encodec | [배포](https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th) | versioned HTTP v0; no weight git revision | `checkpoints/tokenizer-comparison/small-backbone/encodec_24khz-d7cc33bc.th` | 93,171,529 | `d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf` |
| TOTEM | [배포](https://drive.google.com/drive/u/0/folders/1TSwPHDMAhcpe2AKl4xsVbUUmAvd_Tp-Z) | Drive folder; original item ID not recorded | `checkpoints/tokenizer-comparison/small-backbone/totem_final_model.pth` | 1,267,773 | `85b54c65ca75b510073430e6977c33c6ac5b2fa617d53cb1663bf30ebb928fdf` |

소스 코드 commit은 위 clone 표 및 [파일별 원장](docs/third-party-files.csv)의 `source_code_commit`에 기록했다. 코드 commit과 가중치 revision은 다르다. Drive/HTTP 파일에는 Git commit이 없으므로 임의 hash를 만들지 않고 로컬 파일 SHA256으로 식별한다. HeartLang은 고정 Hugging Face commit의 LFS SHA256과 로컬 파일이 일치했다. TOTEM은 원 공개 폴더와 파일 hash를 보존했지만 다운로드 개별 item ID가 기록되지 않아 정확한 단일 파일 URL은 미확정이다. 이 사실은 파일 원장에도 표시했다.

## 외부 clone에 동봉된 가중치·보조 학습 산출물

아래는 clone을 받을 때 함께 받은 파일이다. 동봉 경로의 git blob과 로컬 파일의 일치를 확인했다. 주소·commit·SHA256은 [전체 파일 원장](docs/third-party-files.csv)에 있다.

| 구성요소 | 받은 위치 | 크기(bytes) |
|---|---|---:|
| BIOT | `data/BIOT/pretrained-models/EEG-PREST-16-channels.ckpt` | 13,791,969 |
| BIOT | `data/BIOT/pretrained-models/EEG-SHHS+PREST-18-channels.ckpt` | 13,794,194 |
| BIOT | `data/BIOT/pretrained-models/EEG-six-datasets-18-channels.ckpt` | 13,794,371 |
| LaBraM | `data/LaBraM/checkpoints/labram-base.pth` | 96,612,769 |
| LaBraM | `data/LaBraM/checkpoints/vqnsp.pth` | 94,805,201 |
| ecg_ptbxl_benchmarking | `data/ecg_ptbxl_benchmarking/output/exp0/data/mlb.pkl` | 1,099 |
| ecg_ptbxl_benchmarking | `data/ecg_ptbxl_benchmarking/output/exp0/data/standard_scaler.pkl` | 474 |
| ecg_ptbxl_benchmarking | `data/ecg_ptbxl_benchmarking/output/exp0/models/fastai_xresnet1d101/models/fastai_xresnet1d101.pth` | 22,998,039 |
| ecg_ptbxl_benchmarking | `data/ecg_ptbxl_benchmarking/output/exp0/models/fastai_xresnet1d101/models/tmp.pth` | 7,855,937 |

BIOT3종 중 본 비교의 사용 가중치는 EEG-PREST-16-channels다. LaBraM은 과거 검수용이며 현재 비교에서는 제외했다. benchmark의 동봉 가중치/scaler/label encoder는 다운로드된 외부 사본 목록이며 이번에 평가했다는 뜻은 아니다. ST-MEM의 dummy ECG pickle100개는 가중치가 아닌 예제 데이터이므로 제외 목록에만 둔다.

## 프로젝트 안에 남기는 파생 코드와 라이선스

- `src/backbones/xresnet1d.py`는 위 benchmark commit의 `code/models/xresnet1d.py`를 프로젝트 입력/출력에 맞춘 코드다. `src/backbones/head.py`는 같은 benchmark 계열 head/pooling 연결을 제공한다. 원 라이선스는 `src/backbones/BENCHMARK_LICENSE`에 유지한다. 전체 외부 저장소를 포함하는 것은 아니다.
- 나머지 tokenizer adapter는 외부 clone의 정의를 import하거나 읽으며 clone 자체를 복사해서 게시하지 않는다. 복원에는 별도 clone/가중치가 필요하다.
- 코드와 공개 가중치의 라이선스 범위는 같다고 가정하지 않는다. 각 고정 원본의 LICENSE/README를 따른다. 프로젝트 전체를 특정 라이선스로 새로 지정하지 않았다.
- 공개 encoder의 학습 코호트와 데이터 누출 한계는 [감사 보고](docs/ISSUES.md)를 따른다. 공개 파일의 byte provenance가 training record provenance를 보증하지는 않는다.
- 논문 PDF/HTML/추출문 사본은 `outputs/literature/comparison-methods/` 등 로컬에만 남긴다. 출처 링크는 `docs/LITERATURE.md`, `docs/LITERATURE_METHODS.md`에 있고, 작은 문헌 출처 manifest만 `reports/artifacts/literature/comparison-methods/manifest.json`에 포함한다.
