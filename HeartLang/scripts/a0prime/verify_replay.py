"""Compare a replay's saved test probabilities with an original A0 measurement."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

TASKS = {"cpsc":"cpsc2018", "csn":"csn", "super":"ptb_super", "sub":"ptb_sub",
         "form":"ptb_form", "rhythm":"ptb_rhythm"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact-root",type=Path,required=True)
    p.add_argument("--reference-results",type=Path,required=True,help="Historical output containing */measurement.json")
    p.add_argument("--output",type=Path,help="Defaults to replay_A0_none/reference_comparison.json")
    args=p.parse_args()
    run=args.artifact_root/"results/replay_A0_none"
    rows=[]
    for ref_file in sorted(args.reference_results.glob("*/measurement.json")):
        ref=json.loads(ref_file.read_text())
        if ref["leads"]!=12:
            continue
        task=TASKS[ref["task"]]
        pct=str(round(100*float(ref["train_fraction"])))
        prediction=run/"predictions"/task/pct/"seed_0/linear.npz"
        if not prediction.is_file():
            continue
        config=json.loads((run/"linprobe"/task/pct/"seed_0/config.json").read_text())
        if ref["pretrain_sha256"]!=config["input_checkpoint"]["sha256"]:
            raise ValueError(f"Different pretrained weights: {task}/{pct}")
        with np.load(prediction,allow_pickle=False) as result:
            auc=100*roc_auc_score(result["labels"],result["probabilities"],average="macro")
            count=len(result["record_ids"])
        if count!=ref["n_test"] or config["count"]!=ref["n_train"]:
            raise ValueError(f"Historical cohort size differs: {task}/{pct}")
        rows.append(dict(task=task,percent=int(pct),seed=0,test_n=count,
                         historical_auc_percent=ref["test_auc"],replayed_auc_percent=auc,
                         difference_percentage_points=auc-ref["test_auc"],reference=str(ref_file)))
    if not rows:
        p.exit(1,"No matching historical measurement and completed seed-0 replay found.\n")
    dest=args.output or run/"reference_comparison.json"
    dest.write_text(json.dumps(rows,indent=2)+"\n")
    print(dest)


if __name__=="__main__":
    main()
