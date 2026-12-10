"""Publish the current stages and link the completed comparison in the same result file."""
import json
import re
import time
from datetime import datetime, timedelta, timezone

from axis_vq.matched_three_run import RUN, training_path


ARMS = (("vq_v2", "A0′ v2"), ("axes_a0", "8축"), ("axes_v2", "A0′ v2 입력 + 8축"))


def tail(path):
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        length = f.seek(0, 2)
        f.seek(max(0, length - 131072))
        return f.read().decode(errors="replace")


def stage_progress(arm, stage):
    folder = training_path(arm, stage).parent
    if (folder / "complete.json").is_file():
        return "완료"
    if not (folder / "config.json").is_file():
        return "대기"
    if arm == "vq_v2":
        epoch = re.findall(r"Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\]", tail(folder / "console.log"))
        if epoch:
            n, batch, _ = epoch[-1]
            return f"{n}에포크 진행 중 · {int(batch)//8:,}/1,406 업데이트 지점"
    p = folder / "progress.json"
    if p.is_file():
        info = json.loads(p.read_text())
        return f"{info['epoch']}에포크 · {info['step']:,}/{info['total_updates']:,} 스텝"
    return "학습 초기화 중"


def evaluation_progress(arm, state):
    progress = []
    for pct in (100, 10, 1):
        job = f"{arm}-lp-{pct}"
        if (state / f"{job}.done").is_file():
            progress.append(f"{pct}% 라벨 완료")
        elif (state / f"{job}.log").is_file():
            base = RUN / "eval" / arm / "artifacts" / "results"
            receipts = base.glob(f"*/linprobe/*/{pct}/seed_*/complete.json")
            count = sum(1 for _ in receipts)
            progress.append(f"{pct}% 라벨 {count}/18회 완료")
    return " · ".join(progress) if progress else "대기"


def publish():
    now = datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M KST")
    lines = ["# HeartLang 세 모델 비교", "", f"마지막 확인 {now}", "",
             "교사와 백본은 같은 MIMIC 환자 155,319명의 ECG 720,031건을 사용한다. "
             "교사는 100에포크, 백본은 30에포크를 학습하며 유효 배치 크기는 512다.", "",
             "| 모델 | 1단계 교사 | 2단계 백본 | 선형 평가 |", "|---|---|---|---|"]
    state = RUN / "workflow"
    for key, label in ARMS:
        lp = evaluation_progress(key, state)
        lines.append(f"| {label} | {stage_progress(key, 'teacher')} | {stage_progress(key, 'backbone')} | {lp} |")
    targets = RUN / "v2-targets"
    if not (targets / "complete.json").is_file():
        matches = re.findall(r"targets (\d+)/(\d+)", tail(targets / "prepare.log"))
        if matches:
            done, total = map(int, matches[-1])
            lines.extend(["", f"A0′ v2 박동에서 8축 타깃을 생성한 기록은 {done:,}/{total:,}건이다."])
    lines += ["", "PTB-XL 4개 과제, CPSC2018, CSN에서 같은 학습·검증·시험 목록과 시드 0·1·2로 평가한다. "
              "같은 시험 기록에서 세 모델의 macro-AUROC 차이와 95% 신뢰구간을 계산한다."]
    final = RUN / "eval/comparison.md"
    primary = RUN / "eval/comparison_100.md"
    if final.is_file():
        lines += ["", "[전체 라벨 비율 비교표](eval/comparison.md)"]
    elif primary.is_file():
        lines += ["", "[학습 라벨 100% 비교표](eval/comparison_100.md)"]
    else:
        lines += ["", "세 모델의 학습 라벨 100% 평가가 끝나면 이곳에 첫 비교표가 표시된다."]
    for fail in sorted(state.glob("*.failure.json")):
        name = fail.name.split(".failure.json")[0]
        if not (state / f"{name}.done").exists():
            info = json.loads(fail.read_text())
            lines += ["", f"{name} 단계에 실행 오류가 기록됐다. [실행 로그](workflow/{name}.log)"]
    out = RUN / "results.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out)
    return final.is_file()


if __name__ == "__main__":
    while not publish():
        time.sleep(60)
