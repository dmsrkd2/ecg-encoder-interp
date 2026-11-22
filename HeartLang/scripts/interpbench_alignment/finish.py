"""Append the completed protocol-aligned table without ranking models."""
import json
from pathlib import Path

from aggregate import aggregate, read_csv, write_csv
from common import ARTIFACTS, EXISTING, OFFICIAL, OUT, REPORT, identity, save, sha256, verify_official


def finish():
    verify_official()
    plan = json.loads((OUT / 'execution_plan.json').read_text())
    extraction = json.loads((OUT / 'features/complete.json').read_text())
    rows = read_csv(OUT / 'sae/training_manifest.csv')
    training_seconds = sum(json.loads((Path(row['checkpoint']).parent / 'training_complete.json').read_text())['seconds'] for row in rows)
    value, inputs, signature = aggregate(rows, OUT / 'sae/patient_bootstrap')
    previous = json.loads((OUT / 'heartlang_reaggregation.json').read_text())
    if signature != previous['patient_signature']:
        raise ValueError('Public reproduction and HeartLang use different patient bootstrap designs')
    reference = read_csv(ARTIFACTS / 'official_table_s1.csv')
    difference = value['aligned_auc']-.314
    reproduced = abs(difference) <= .01
    comparability = ('ST-MEM 검증이 사전 허용오차 안에 들어왔다. 같은 집계 정의의 기술 비교로 나란히 제시할 수 있지만, '
                     '허용오차 통과가 모든 입력·가중치·측정 조건의 동등성을 증명하지는 않는다.' if reproduced else
                     'ST-MEM 재현이 사전 허용오차를 벗어났다. 집계 정의의 일치와 원 논문 수치의 실증적 비교 가능성은 별개다. '
                     '공개 모델 논문 값은 참조로만 두고 HeartLang과의 직접 정량 비교 가능성은 보류한다.')
    value.update(model='ST-MEM', paper_rounded_auc=.314, difference_from_paper_rounded=difference,
                 reproduction='재현' if reproduced else '불일치')
    write_csv(ARTIFACTS / 'st_mem_reproduction.csv', [value])
    final = []
    for row in reference:
        is_stmem = row['model'] == 'ST-MEM'
        final.append({'model': row['model'], 'source': '공식 Table S1', 'official_auc': row['paper_auc'],
                      'official_ci_low': row['paper_ci_low'], 'official_ci_high': row['paper_ci_high'],
                      'previous_heartlang_auc': '', 'aligned_auc': value['aligned_auc'] if is_stmem else '',
                      'ci_low': value['ci_low'] if is_stmem else '', 'ci_high': value['ci_high'] if is_stmem else '',
                      'status': value['reproduction'] if is_stmem else '원 논문 인용; 독립 실행 안 함'})
    for row in read_csv(ARTIFACTS / 'heartlang_alignment.csv'):
        final.append({'model': row['model'], 'source': '기존 SAE75셀 재사용', 'official_auc': '',
                      'official_ci_low': '', 'official_ci_high': '', 'previous_heartlang_auc': row['previous_auc'],
                      'aligned_auc': row['aligned_auc'], 'ci_low': row['ci_low'], 'ci_high': row['ci_high'],
                      'status': '기존 보고서와 동일한 정의·같은 값'})
    write_csv(ARTIFACTS / 'aligned_comparison.csv', final)
    save(OUT / 'public_reaggregation.json', {**identity(), 'inputs_sha256': inputs,
                                             'patient_signature': signature, 'results': value})
    report = REPORT.read_text().split('\n<!-- ALIGNMENT_RESULTS -->')[0]
    report = report.replace('현재 상태: 정의 고정 완료. 공개 산출물 확인 및 자원 추정 후 기존 셀 재집계와 필요한 공개 모델 재현을 진행한다. 수치 표는 완료 후 추가한다.',
                            '현재 상태: 공식 정의 확인, HeartLang300셀 재집계, ST-MEM75셀 독립 재현 및 환자 bootstrap 완료.')
    lines = ['', '<!-- ALIGNMENT_RESULTS -->', '## 4. 원 산출물의 공개 범위와 실제 실행', '',
             '고정 커밋의 Git tree에는 셀별/폭별 수치 CSV·NPZ가 없고 GitHub release도0개였다. '
             '`paper/generated/paper_facts.json`에는 최종 모델 AUC와 CI가 있지만 적분 전 값이 없어 독립 재집계에는 부족하다. '
             '이를 Table S1 참조값으로만 읽고 ST-MEM은 처음부터 재현했다. '
             '공식 CSV의 존재를 나열한 audit/checksum 파일은 원 CSV 자체가 아니므로 원 결과로 간주하지 않았다.', '',
             '기존 동일 SAE 격자 실행 시간으로 추정한 ST-MEM75셀 예산은4.01 GPU시간, 두 GPU 학습 경과 약2.01시간이었다. '
             '필요한 다섯 층·다섯 폭·세 시드만 실행하고 추가 폭·최적층 탐색·미세조정은 하지 않았다. '
             '선택적 ECG-JEPA75셀은 ST-MEM 전체 검증을 우선하여 보류했다.', '',
             'ST-MEM은 EchoNext 자산 영수증의 공개 인코더와 SHA-256을 대조했다. '
             'PTB로 미세조정한 체크포인트는 사용하지 않았다. '
             'WFDB의 원500Hz digital 표본을 임시 MAT의 val로 옮겨 공식 loader가 처리하게 했다. '
             '첫 연결에서 AVR/AVL/AVF와 aVR/aVL/aVF의 표기 차이로 중단돼, 임시 헤더의 대소문자 표기만 고쳤다. '
             '그 전 부분 파일과 로그는 recovery/header_case_v1에 보존했다. 파형·층·분할·지표·판정 기준은 바꾸지 않았다. '
             '공식 어댑터·SAE 학습·환자 bootstrap 스크립트는 수정하지 않았다.', '',
             f"공개 인코더: `{plan['checkpoint']}`. SHA-256: `{plan['checkpoint_sha256']}`. "
             f"공식 특징 추출 실제 {extraction['seconds']/60:.2f}분, SAE75셀 학습 합계 {training_seconds/3600:.2f} GPU시간이었다.", '',
             '## 5. 같은 정의의 수치', '',
             '| 모델 | 공식 S1 AUC [환자95% 구간] | 기존 HeartLang AUC | 이번 동일 정의 AUC [환자95% 구간] | 확인 상태 |',
             '|---|---|---|---|---|']
    for row in final:
        paper = (f"{float(row['official_auc']):.6f} [{float(row['official_ci_low']):.6f}, {float(row['official_ci_high']):.6f}]"
                 if row['official_auc'] != '' else '—')
        aligned = (f"{float(row['aligned_auc']):.6f} [{float(row['ci_low']):.6f}, {float(row['ci_high']):.6f}]"
                   if row['aligned_auc'] != '' else '—')
        old = f"{float(row['previous_heartlang_auc']):.6f}" if row['previous_heartlang_auc'] != '' else '—'
        lines.append(f"| {row['model']} | {paper} | {old} | {aligned} | {row['status']} |")
    lines += ['', f"ST-MEM 재현 판정: **{value['reproduction']}**. 이번 값과 사전 지정한 논문0.314의 차이는 {difference:+.6f}이며, "
              '절대 차이≤0.01이라는 실행 전 기준만 적용했다. 논문의 더 정밀한 점 추정치와 CI도 표에 함께 기재했다.', '',
              comparability, '',
              'HeartLang 네 백본의 기존 수치와 새 수치는 같다. 기존 집계도 공식 log-E 적분과 동일75셀 평균을 사용했다. '
              '그러므로 새 값을 별도 정의의 접근성으로 교체할 필요가 없다. 평균 순서의 수치 차이는 부동소수점 반올림 범위였다. '
              'HeartLang SAE 재학습이나 추가 층·폭 학습은 하지 않았다.', '',
              '기존 보고서 말미의 공개 모델 참고값은 E=8 calibration 표에서 온 값이다. 예를 들어 ST-MEM SAE1D .311과 '
              'ECG-JEPA .342는 다섯 폭을 적분한 Table S1의 .314와 .351과 요약 범위가 다르다. '
              '근거: 공식 `paper/generated/paper_table_accessibility_calibration.tex:5–10`, '
              '`paper/sections/benchmark_design_multiscale.tex:59–61`. HeartLang 본문의 네 주요 값은 이미 Table S1 방식이다.', '',
              '## 6. 어댑터 차이와 비교의 한계', '',
              '| 항목 | 공식 공개 모델 경로 | HeartLang 네 백본 | 남는 차이 |', '|---|---|---|---|',
              '| 기록 평균 | 어댑터가 저장한 모든 층 토큰을 공식 build_probe_features에서 평균. ST-MEM hook은 SEP를 별도 제외하지 않음 | CLS와 channel0 패딩을 제외한 평균 | 같은 d=768이어도 readout 지지집합이 다름 |',
              '| 입력 | ST-MEM 공식 어댑터는 리드별 기록 z 뒤500Hz5000표본,250Hz2500표본 재표본화 및 중앙9초2250표본 |100Hz, 공식 train만의 단일 scalar StandardScaler. A0와 v2 own_mask 입력 | 앞단 정규화·관찰 시간·토큰화 차이가 남음 |',
              '| 표현 표준화 | SAE 학습 train 좌표별 평균/σ | 같은 공식 SAE 표준화 | 이 단계는 같지만 입력의 차이를 없애지는 않음 |',
              '| 초기화 | 공개 사전학습 인코더 고정 | 학습 A0/v2는30/200epoch, 무작위 쌍은 같은 초기화0의 고정 가중치 | 사전학습 예산과 초기화 통제의 범위가 다름 |',
              '| 패딩 영향 | 모델별 원 attention·특수 토큰 처리 | 평균에서는 패딩 제외, attention에는 남음 | 패딩·시간·채널 메타정보의 경로를 분리하지 않음 |', '',
              '집계 정의와 수치 축은 맞지만 파형 인터페이스까지 동일한 통제 비교가 된 것은 아니다. '
              '공식 코드의 어댑터를 그대로 호출했다는 사실과 각 모델 원 저자의 native 전처리 전체가 같다는 주장은 구별한다. '
              '49개 자동 측정값에는 박동 경계·R검출·리듬 통계에서 유래한 값이 있어 분할 변경과 직접 연관될 수 있다. '
              '이 표에서 임상 정보량·진단 성능·모델 우월성의 순위를 결론 내리지 않는다.', '',
              '환자 구간은 고정 체크포인트·SAE·선택 좌표 아래 표본 불확실성이다. 공개 모델 원 논문의 환자별 예측/manifest가 배포되지 않아 '
              '논문 값과 HeartLang 사이의 paired 차이 CI는 계산하지 않았다. 이번 ST-MEM 재현과 HeartLang은 같은 로컬 manifest·환자 재표집 해시를 확인했다.', '',
              '근거 코드: `HeartLang/scripts/interpbench/adapter.py:120–155,191–208`; '
              '공식 `benchmark_v1/adapters/st_mem.py:33–45,119–143`, `scripts/build_probe_features.py:107–125`.', '',
              '집계 CSV: [동일 정의 비교](artifacts/interpbench_alignment/aligned_comparison.csv), '
              '[HeartLang 기존/새 값](artifacts/interpbench_alignment/heartlang_alignment.csv), '
              '[49개 개념 원천](artifacts/interpbench_alignment/concepts.csv). '
              '체크포인트·특징·환자별 출력·bootstrap 배열은 Git에 넣지 않는다.', '']
    REPORT.write_text(report+'\n'.join(lines))
    save(OUT / 'report_complete.json', {**identity(), 'report_sha256': sha256(REPORT)})
    print(f"Table S1 정합성 보고서 완료: ST-MEM {value['reproduction']}, HeartLang 기존 값 유지", flush=True)
