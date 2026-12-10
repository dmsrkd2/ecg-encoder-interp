"""Pair runs by test ID and class, then report AUC, seed variability and paired bootstrap intervals."""
import argparse
import hashlib
import sys
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.a0prime.phase2_provenance import identity, sha256

TASKS = ("cpsc2018", "csn", "ptb_super", "ptb_sub", "ptb_form", "ptb_rhythm")
TASK_DATASET = {t: ("PTB-XL" if t.startswith("ptb_") else t.upper()) for t in TASKS}
METHODS = ("linear", "code_global", "code_lead", "random_global", "random_lead")
RUNS = ("A0_none", "A0prime_v2_own", "A0prime_v2_none")
SEEDS = (0, 1, 2)
PCTS = (100, 10, 1)


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        ids, names = f["record_ids"].astype(str), f["class_names"].astype(str)
        y, p = f["labels"], f["probabilities"]
    if ids.ndim!=1 or names.ndim!=1 or len(set(ids))!=len(ids) or len(set(names))!=len(names):
        raise ValueError(f"Duplicate or malformed axes in {path}")
    if y.shape!=(len(ids),len(names)) or p.shape!=y.shape or not np.isin(y,[0,1]).all():
        raise ValueError(f"Invalid labels or matrix shape in {path}")
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError(f"Prediction is not a probability in {path}")
    i,j = np.argsort(ids), np.argsort(names)
    return ids[i],names[j],y[np.ix_(i,j)].astype(np.uint8),p[np.ix_(i,j)].astype(np.float64)


def checked_pair(reference, current):
    if not all(np.array_equal(a,b) for a,b in zip(reference[:3],current[:3])):
        raise ValueError("Test IDs, label names or labels differ between paired predictions")


def auc_by_label(y, p):
    return np.array([roc_auc_score(y[:,j], p[:,j]) if 0 < y[:,j].sum() < len(y)
                     else np.nan for j in range(y.shape[1])])


def ranks(y, scores):
    # Only positive→negative comparisons matter. Precompute score ranks once,
    # including tie intervals, before changing observation weights in resamples.
    pos = np.flatnonzero(y)
    neg = np.flatnonzero(y == 0)
    neg = neg[np.argsort(scores[neg],kind="stable")]
    lo = np.searchsorted(scores[neg], scores[pos], side="left")
    hi = np.searchsorted(scores[neg], scores[pos], side="right")
    return pos, neg, lo, hi


def weighted_auc(weights, plan):
    pos,neg,lo,hi = plan
    if not len(pos) or not len(neg):
        return np.full(len(weights),np.nan)
    nw = np.cumsum(weights[:,neg],axis=1,dtype=np.int32)
    nw = np.pad(nw,((0,0),(1,0)))
    pw = weights[:,pos]
    correct = ((nw[:,lo]+nw[:,hi])*pw).sum(axis=1,dtype=np.float64)*.5
    denom = nw[:,-1].astype(np.float64)*pw.sum(axis=1)
    return np.divide(correct,denom,where=denom>0,out=np.full(len(weights),np.nan))


def paired_bootstrap(y, baseline, candidate, selections, n_boot=2000, seed=0):
    plans = [(ranks(y[:,j],baseline[:,j]),ranks(y[:,j],candidate[:,j])) for j in range(y.shape[1])]
    n = len(y)
    buf = {name:[] for name in selections}
    rng = np.random.RandomState(seed)
    for first in range(0,n_boot,32):
        block = min(32,n_boot-first)
        draws = rng.randint(n,size=(block,n))
        weights = np.bincount((draws + (np.arange(block)*n)[:,None]).ravel(),minlength=n*block).reshape(block,n)
        diff = np.column_stack([weighted_auc(weights,b)-weighted_auc(weights,a) for a,b in plans])
        for name, mask in selections.items():
            if mask.any():
                values = diff[:,mask].mean(axis=1)
                buf[name].extend(values[np.isfinite(values)].tolist())
    return {k: dict(replicates=n_boot, defined=len(v), interval=np.percentile(v,[2.5,97.5]).tolist() if v else None)
            for k,v in buf.items()}


def measures(y, names, base, cand, bootstrap):
    npos = y.sum(axis=0)
    eligible = (npos >= 10) & (npos < len(y))
    all_labels = np.ones(len(names),dtype=bool)
    selections = {"primary":eligible, "paper":all_labels}
    mb,mc = np.mean(base,axis=0), np.mean(cand,axis=0)
    bseed = np.stack([auc_by_label(y,p) for p in base])
    cseed = np.stack([auc_by_label(y,p) for p in cand])
    bmean,cmean = auc_by_label(y,mb),auc_by_label(y,mc)
    ci = paired_bootstrap(y,mb,mc,selections,n_boot=bootstrap) if bootstrap else {}
    sections = {}
    for name, selected in selections.items():
        item = {"included":names[selected].tolist(), "excluded":names[~selected].tolist(),"classes":int(sum(selected)),
                "test_positive_counts":{str(label):int(count) for label,count in zip(names,npos)},
                "constant_test_classes":names[(npos==0)|(npos==len(y))].tolist()}
        if selected.any() and np.isfinite(cmean[selected]).all():
            by = bseed[:,selected].mean(axis=1)
            cy = cseed[:,selected].mean(axis=1)
            delta = cy-by
            sd = float(delta.std(ddof=1)) if len(delta)>1 else None
            item.update(base_seed=by.tolist(),candidate_seed=cy.tolist(),delta_seed=delta.tolist(),
                        base_mean=float(by.mean()),candidate_mean=float(cy.mean()),
                        base_sd=float(by.std(ddof=1)) if len(by)>1 else None,
                        candidate_sd=float(cy.std(ddof=1)) if len(cy)>1 else None,
                        mean_seed_delta=float(delta.mean()),sd_paired_seed_delta=sd,
                        exceeds_seed_sd=bool(delta.mean()>sd) if sd is not None else None,
                        base_ensemble=float(bmean[selected].mean()),candidate_ensemble=float(cmean[selected].mean()),
                        ensemble_delta=float((cmean[selected]-bmean[selected]).mean()))
        if name in ci:
            item["bootstrap"]=ci[name]
        sections[name]=item
    return sections


def decision(rows, budget):
    tests={r["task"]:r for r in rows if r["method"]=="linear" and r["pct"]==100 and r["seeds"]==list(SEEDS)}
    if budget=="smoke" or set(tests)!=set(TASKS):
        return "판정 보류", "스모크 또는 여섯 태스크의 100%·세 시드 결과 미완료"
    good_datasets=set()
    robust=True
    for task in TASKS:
        p=tests[task]["primary"]
        interval=p.get("bootstrap",{}).get("interval")
        if interval is None or p.get("ensemble_delta") is None:
            return "판정 보류", "평가할 라벨 또는 유효한 CI 부족"
        if p["ensemble_delta"]<=-.005:
            robust=False
        if interval[0]>0:
            good_datasets.add(TASK_DATASET[task])
            robust=robust and all(v>0 for v in p["delta_seed"])
    result="호의적" if len(good_datasets)>=2 and robust else "호의적 기준 미충족"
    reason=f"100%에서 CI 하한이 양수인 데이터셋 {len(good_datasets)}개"
    if budget=="full_ep30":
        return "30 epoch 예비 "+result, reason+". 사전 지정한 기준을 중간 체크포인트에 적용한 결과"
    return result, reason


def number(x):
    return "—" if x is None else f"{x:.4f}"


def mean_sd(item,which):
    return number(item.get(which+"_mean"))+" ± "+number(item.get(which+"_sd"))


def per_method_rows(results, budget):
    all_rows=[]
    computed={}
    for candidate in RUNS[1:]:
        for pct in PCTS:
            for task in TASKS:
                for method in METHODS:
                    inputs, actual_seeds, receipts=[],[],{}
                    for seed in SEEDS:
                        files=[results/f"{budget}_{run}"/"predictions"/task/str(pct)/f"seed_{seed}"/(method+".npz")
                               for run in (RUNS[0],candidate)]
                        if not all(p.exists() for p in files): continue
                        a,b=map(load_npz,files)
                        checked_pair(a,b)
                        if inputs: checked_pair(inputs[0][0],a)
                        inputs.append((a,b))
                        actual_seeds.append(seed)
                        for file in files:
                            receipts[str(file.relative_to(results))]=sha256(file)
                    if not inputs: continue
                    _,names,y,_ = inputs[0][0]
                    b=2000 if len(actual_seeds)==3 else 0
                    # The same frozen v2 codes can legitimately be used under both pretraining input-mask arms.
                    # Reuse statistics only when ID/label axes and all six probability matrices match byte-for-byte.
                    h=hashlib.sha256()
                    for arr in (*inputs[0][0][:3], *(item[3] for pair in inputs for item in pair)):
                        h.update(np.ascontiguousarray(arr).tobytes())
                    key=(tuple(actual_seeds),b,h.hexdigest())
                    if key not in computed:
                        computed[key]=measures(y,names,[u[0][3] for u in inputs],[u[1][3] for u in inputs], b)
                    all_rows.append(dict(task=task,pct=pct,method=method,candidate=candidate,
                                         seeds=actual_seeds,test_records=len(y),input_sha256=receipts,
                                         sorted_test_ids_sha256=hashlib.sha256("\n".join(inputs[0][0][0]).encode()).hexdigest(),
                                         **computed[key]))
    return all_rows


def write_report(results,budget,target,rows):
    choices={r:decision([i for i in rows if i["candidate"]==r],budget) for r in RUNS[1:]}
    lines=["# HeartLang A0prime Phase 2", "", f"**주 판정: {choices[RUNS[1]][0]}** · {choices[RUNS[1]][1]}",
           "",f"예산: {budget}. 방향은 후보 − A0이며 AUROC는 0–1 단위다. 주 판정은 test 양성 10건 미만 또는 단일값 라벨을 제외한다. "
           "논문판은 모든 라벨을 포함하며 단일값 라벨이 있으면 정의되지 않는다.", "",
           "CI는 동일 test 기록을 양쪽에 함께 2,000회 복원추출한 백분위 구간이다. 세 시드 확률을 먼저 평균하고 "
           "라벨 축을 고정했다. 복원표본에서 선택 라벨의 AUC가 하나라도 정의되지 않으면 해당 반복을 제외하고 유효 수를 표시한다. "
           "표의 SD는 표본표준편차이며 SD 비교는 부호가 있는 시드별 paired 차이 평균이 그 표준편차보다 큰지를 표시한다.", ""]
    if budget=="full_ep30":
        lines[0] += " · 30 epoch 중간 평가"
        lines[3:3] = ["", "백본은 200 epoch 일정으로 사전학습하던 중 저장한 30 epoch 체크포인트다. "
                       "이 표는 해당 체크포인트로 수행한 linear probing의 조기 비교이며, "
                       "200 epoch 학습 종료 후 결과는 별도로 평가한다. "
                       "각 run의 완료된 태스크·비율·시드만 집계하고 미완료 항목을 표시한다."]
    for cand in RUNS[1:]:
        lines += [f"## {cand} − A0", "",f"{choices[cand][0]}. {choices[cand][1]}.",""]
        local=[r for r in rows if r["candidate"]==cand]
        for pct in PCTS:
            lines += [f"### 훈련 {pct}%", "",
                      "각 칸은 주 라벨의 A0 → 후보 macro-AUROC(시드 평균).",
                      "", "| 태스크 | LP | 학습 VQ 전체 | 학습 VQ 리드별 | 무학습 VQ 전체 | 무학습 VQ 리드별 |",
                      "|---|---:|---:|---:|---:|---:|"]
            indexed={(r["task"],r["method"]):r["primary"] for r in local if r["pct"]==pct}
            for task in TASKS:
                if any((task,m) in indexed for m in METHODS):
                    scores=[indexed.get((task,m),{}) for m in METHODS]
                    cells=[number(x.get("base_mean"))+" → "+number(x.get("candidate_mean")) if x else "—" for x in scores]
                    lines.append("| "+task+" | "+" | ".join(cells)+" |")
            lines += ["", "| 태스크 | 측정 | 시드 | A0 평균 ± SD | 후보 평균 ± SD | 시드별 차이 | Δ > SD¹ | 앙상블 Δ [95% CI] | 유효 B | 논문판 A0 / 후보 |",
                      "|---|---|---|---:|---:|---|---|---|---|---|"]
            for r in local:
                if r["pct"]!=pct: continue
                p,full=r["primary"],r["paper"]
                inter=p.get("bootstrap",{}).get("interval")
                disp=number(p.get("ensemble_delta"))
                if inter: disp += f" [{number(inter[0])}, {number(inter[1])}]"
                lines.append(f"| {r['task']} | {r['method']} | {','.join(map(str,r['seeds']))} | {mean_sd(p,'base')} | "
                             f"{mean_sd(p,'candidate')} | {', '.join(number(v) for v in p.get('delta_seed',[])) or '—'} | "
                             f"{ {True:'예',False:'아니요',None:'—'}[p.get('exceeds_seed_sd')] } | {disp} | "
                             f"{p.get('bootstrap',{}).get('defined','—')} | {mean_sd(full,'base')} / {mean_sd(full,'candidate')} |")
            if not any(r["pct"]==pct for r in local): lines.append("| 미완료 | | | | | | | | | |")
            lines.append("")
    lines += ["## 논문판 · 전체 라벨의 paired 비교", "",
              "| 후보 | 태스크 | 비율 | 측정 | 시드 | A0 평균 ± SD | 후보 평균 ± SD | 시드별 Δ | Δ > SD¹ | 앙상블 Δ [95% CI] | 유효 B |",
              "|---|---|---:|---|---|---:|---:|---|---|---|---:|"]
    for r in rows:
        f=r["paper"]
        b=f.get("bootstrap",{})
        interval=b.get("interval")
        d=number(f.get("ensemble_delta"))
        if interval: d+=f" [{number(interval[0])}, {number(interval[1])}]"
        lines.append(f"| {r['candidate']} | {r['task']} | {r['pct']} | {r['method']} | {','.join(map(str,r['seeds']))} | "
                     f"{mean_sd(f,'base')} | {mean_sd(f,'candidate')} | "
                     f"{', '.join(number(v) for v in f.get('delta_seed',[])) or '—'} | "
                     f"{ {True:'예',False:'아니요',None:'—'}[f.get('exceeds_seed_sd')] } | {d} | {b.get('defined','—')} |")
    lines += ["", "¹ 시드별 차이 평균 > 시드별 차이의 표본 SD. trained/random × global/lead 는 동결 VQ의 "
              "실제 단어 코드 빈도를 이용한 L2 로지스틱 회귀다. 빈 단어는 제외한다.", "",
              "## 제외 라벨 및 평가 범위",""]
    for task in TASKS:
        example=next((r for r in rows if r["task"]==task),None)
        if example:
            labs=example["primary"]["excluded"]
            constant=example["primary"]["constant_test_classes"]
            lines.append(f"- {task} · test {example['test_records']} · 주 판정 제외: {', '.join(labs) or '없음'} · "
                         f"전체 test 라벨 값이 일정해 AUC를 구할 수 없는 라벨: {', '.join(constant) or '없음'}")
        else: lines.append(f"- {task} · 결과 미완료")
    diagnostics={}
    lines += ["","## 내재 지표와 누출 진단",""]
    for run in RUNS:
        directory=results/f"{budget}_{run}"
        diagnostics[run]={}
        for key,rel in [("intrinsic","intrinsic.json"),("leakage","pretrain/leakage.json")]:
            path=directory/rel
            if path.exists():
                value=json.loads(path.read_text())
                diagnostics[run][key]=value
                if key=="intrinsic":
                    words=value["all_records"]
                    text=(f"{value['records']}건 중 공통 안정 기록 {value['stable_records']}, 일치 "
                          f"{value['adjacent_equal']}/{value['adjacent_pairs']} ({number(value['adjacent_match_rate'])}), "
                          f"전체 사용 코드 {words['used_codes']}/8192, perplexity {number(words['perplexity'])}, "
                          f"절단 비율 {number(value['truncated_fraction'])}")
                else:
                    bins=value.get("bins",[])
                    if bins:
                        text="; ".join(f"{v['hr_bin']}: {number(v['raw_rate'])} → {number(v['effective_rate'])} "
                                      f"(가린 자기 표본 {v['masked_own_samples']})" for v in bins)
                    else: text=json.dumps(value,ensure_ascii=False)
            else: text="미완료"
            lines.append(f"- {run} · {key}: {text}")
    coverage={}
    for run in RUNS:
        base=results/f"{budget}_{run}"/"predictions"
        expected=[Path(task)/str(pct)/f"seed_{seed}"/(method+".npz")
                  for task in TASKS for pct in PCTS for seed in SEEDS for method in METHODS]
        missing=[str(p) for p in expected if not (base/p).is_file()]
        coverage[run]=dict(present=len(expected)-len(missing),expected=len(expected),missing=missing)
    lines+=["","예측 파일 범위 (전체 6 태스크 × 3 비율 × 3 시드 × 5 측정).",
            " / ".join(f"{k} {v['present']}/{v['expected']}" for k,v in coverage.items())+"."]
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text("\n".join(lines)+"\n")
    target.with_suffix(".json").write_text(json.dumps(dict(budget=budget,decisions=choices,rows=rows,
                                                           diagnostics=diagnostics,coverage=coverage,provenance=dict(**identity(),bootstrap_replicates=2000, bootstrap_seed=0,primary_positive_cutoff=10)),ensure_ascii=False,indent=2,
                                                     allow_nan=False)+"\n")
    return choices


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root",type=Path,required=True)
    parser.add_argument("--budget",choices=["smoke","screening","full","full_ep30"],required=True)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[2]/"reports/a0prime_results.md")
    args=parser.parse_args(argv)
    rows=per_method_rows(args.results_root,args.budget)
    print(write_report(args.results_root,args.budget,args.output,rows))


if __name__=="__main__":
    main()
