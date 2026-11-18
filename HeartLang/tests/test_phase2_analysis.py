
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.a0prime.aggregate import checked_pair, decision, load_npz, main as aggregate_main, measures, paired_bootstrap, ranks, weighted_auc, TASKS
from scripts.a0prime.code_probe import K, histogram, write_prediction
from scripts.a0prime.intrinsic import consecutive_counts, stable_rr


def test_code_frequencies_padding_and_consecutive_pairs():
    leads=np.array([[1,1,1,2,2,0],[0,0,0,0,0,0]])
    codes=np.array([[0,0,1,0,2,65535],[65535]*6],dtype=np.uint16)
    g=histogram(codes,leads,False)
    h=histogram(codes,leads,True)
    assert g.shape==(2,K) and h.shape==(2,12*K)
    assert np.isclose(g[0,0],3/5) and np.isclose(h[0,0],2/3) and np.isclose(h[0,K],1/2)
    assert h[1].nnz==0 and consecutive_counts(codes,leads)==(1,3)
    assert stable_rr(np.array([1,51,105])) and not stable_rr(np.array([1,51,106]))
    assert not stable_rr(np.array([1,40]))


def test_weighted_auc_and_paired_resamples_match_sklearn_with_ties():
    truth=np.array([0,1,1,0,1,0,0],dtype=np.uint8)
    a=np.array([.2,.5,.5,.3,.1,.5,.8])
    b=np.array([.1,.4,.7,.6,.7,.7,.2])
    weights=np.array([[2,1,0,1,3,0,0],[0,0,0,0,0,1,1]])
    out=weighted_auc(weights,ranks(truth,a))
    sample=np.repeat(np.arange(7),weights[0])
    assert np.isclose(out[0],roc_auc_score(truth[sample],a[sample])) and np.isnan(out[1])
    actual=paired_bootstrap(truth[:,None],a[:,None],b[:,None],{"t":np.array([True])},64,4)["t"]
    draws=np.random.RandomState(4).randint(7,size=(64,7))
    reference=[roc_auc_score(truth[i],b[i])-roc_auc_score(truth[i],a[i]) for i in draws if len(set(truth[i]))==2]
    assert actual["defined"]==len(reference)
    np.testing.assert_allclose(actual["interval"],np.percentile(reference,[2.5,97.5]))


def test_id_and_label_reordering_and_constant_truth(tmp_path):
    ids=["b","a","c"]
    labels=["Z","A"]
    y=np.array([[1,0],[0,0],[1,0]])
    p=np.array([[.1,.3],[.8,.4],[.6,.7]])
    a,b=tmp_path/"a.npz",tmp_path/"b.npz"
    write_prediction(a,ids,y,p,labels)
    write_prediction(b,ids[::-1],y[::-1,::-1],p[::-1,::-1],labels[::-1])
    ra,rb=load_npz(a),load_npz(b)
    checked_pair(ra,rb)
    for x,z in zip(ra,rb): np.testing.assert_array_equal(x,z)
    result=measures(ra[2],ra[1],[ra[3]],[rb[3]],0)
    assert set(result["primary"]["excluded"])==set(labels)
    assert not result["paper"].get("base_seed") and result["paper"]["constant_test_classes"]==["A"]


def test_decision_requires_two_datasets_and_all_positive_seed_deltas():
    rows=[dict(task=t,pct=100,method="linear",seeds=[0,1,2],primary=dict(ensemble_delta=.01,
          delta_seed=[.01,.01,.01],bootstrap={"interval":[.001,.019] if t in ("csn","ptb_form") else [-.02,.03]}))
          for t in TASKS]
    assert decision(rows,"screening")[0]=="호의적"
    assert decision(rows,"full_ep30")[0]=="30 epoch 예비 호의적"
    rows[1]["primary"]["delta_seed"][2]=0
    assert decision(rows,"screening")[0]=="호의적 기준 미충족"
    assert decision(rows,"smoke")[0]=="판정 보류"


def test_epoch30_report_keeps_scope_and_reports_missing_arm(tmp_path):
    results=tmp_path/"results"
    truth=(np.arange(40)%2)[:,None]
    probability=truth*.8+.1
    ids=np.arange(40).astype(str)
    suffix="predictions/cpsc2018/100/seed_0/linear.npz"
    for run in ("A0_none","A0prime_v2_own"):
        write_prediction(results/f"full_ep30_{run}"/suffix,ids,truth,probability,["label"])
        write_prediction(results/f"full_{run}"/suffix,ids,truth,1-probability,["label"])
    target=tmp_path/"report.md"
    aggregate_main(["--results-root",str(results),"--budget","full_ep30","--output",str(target)])
    report=json.loads(target.with_suffix(".json").read_text())
    assert report["budget"]=="full_ep30"
    assert len(report["rows"])==1
    assert report["rows"][0]["primary"]["candidate_mean"]==1
    assert report["decisions"]["A0prime_v2_own"][0]=="판정 보류"
    assert report["decisions"]["A0prime_v2_none"][0]=="판정 보류"
    assert report["coverage"]["A0prime_v2_none"]["present"]==0
    markdown=target.read_text()
    assert "30 epoch 중간 평가" in markdown
    assert "200 epoch 학습 종료 후 결과는 별도로 평가" in markdown


def test_constant_full_label_does_not_invalidate_fixed_primary_interval():
    n=40
    y=np.column_stack([np.arange(n)%2, np.zeros(n,int), np.arange(n)==0])
    p=np.arange(n)[:,None]*np.array([[.001,.002,.003]])
    r=measures(y,np.array(["common","absent","rare"]),[p]*3,[p]*3,2000)
    assert r["primary"]["bootstrap"]["defined"]==2000
    assert r["primary"]["bootstrap"]["interval"]==[0.,0.]
    assert r["paper"]["bootstrap"]=={"replicates":2000,"defined":0,"interval":None}
    assert r["paper"]["constant_test_classes"]==["absent"]


def test_negative_seed_difference_never_exceeds_positive_sd():
    y=(np.arange(30)%2)[:,None]
    good=y*.8+.1
    bad=1.-good
    r=measures(y,np.array(["x"]),[good]*3,[bad]*3,0)["primary"]
    assert r["mean_seed_delta"]==-1 and r["sd_paired_seed_delta"]==0 and r["exceeds_seed_sd"] is False
