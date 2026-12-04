import argparse, csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from cascaded_auth.ksd import AnomalyScorer
from research_tests.metrics import metrics

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="research_tests/results/typing.csv");a=p.parse_args()
    rows=list(csv.DictReader(open(a.input,newline="")))
    groups={s:[r for r in rows if r["split"]==s] for s in ("calibration","test")}
    ids=lambda rs:{(r["participant"],r["session"]) for r in rs}
    if ids(groups["calibration"]) & ids(groups["test"]):raise ValueError("Session leakage across splits")
    def score(rs):
        scorer=AnomalyScorer();scorer.load()
        x=np.array([[float(r[f"f{i}"]) for i in range(12)] for r in rs])
        raw=scorer.model.score_samples(x)
        return np.array([int(r["label"]) for r in rs]),1/(1+np.exp(10*(raw-scorer.model.offset_)))
    y,s=score(groups["calibration"]); yt,st=score(groups["test"])
    fpr,tpr,thresholds=roc_curve(y,s)
    candidates=[(float(t),metrics(y,s>=t)) for t in thresholds if np.isfinite(t)]
    t,m=min(candidates,key=lambda pair:(abs(pair[1]["FAR"]-pair[1]["FRR"]),pair[1]["FAR"]+pair[1]["FRR"]))
    result={"fixed_threshold":t,"calibration":m,"test":metrics(yt,st>=t),"test_auc":roc_auc_score(yt,st),"note":"Fixed-threshold offline scoring; no warm-up or live gating. Do not use enrolment sessions as test data."}
    out=Path("research_tests/results/threshold.json");out.parent.mkdir(exist_ok=True);out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=="__main__":main()
