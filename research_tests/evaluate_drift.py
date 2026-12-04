"""Controlled drift ablation using the actual verification-gated offset updater.
Real typing features, ideal verification labels; no live model or history changes.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from cascaded_auth.ksd import AnomalyScorer, MODEL_FILE
from cascaded_auth.recalibrator import VerificationGatedRecalibrator, MIN_VERIFIED_SAMPLES
from research_tests.metrics import metrics

OUT = Path("research_tests/results")

class FixedBaseScorer:
    """Isolate offset update from rolling baseline and warm-up side effects."""
    def __init__(self, model, base):
        self.model = model
        self.base = base
        self.threshold_offset = 0.
    def score(self, vec):
        raw = float(self.model.score_samples([vec])[0])
        return float(1/(1+np.exp(10*(raw-self.model.offset_))))
    def threshold(self):
        return float(np.clip(self.base+self.threshold_offset,0,1))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threshold",type=float,default=.18)
    p.add_argument("--input",default=str(OUT/"typing.csv"))
    a=p.parse_args()
    if not 0<a.threshold<1:p.error("Threshold must be between 0 and 1")
    groups={}
    with open(a.input,newline="") as f:
        for r in csv.DictReader(f):
            if r["session"] not in {"D01","D02","D03","D04"}:continue
            groups.setdefault(r["session"],[]).append(r)
    expected={"D01":("P01",0,"calibration",60),"D02":("P02",1,"calibration",20),
              "D03":("P01",0,"test",30),"D04":("P02",1,"test",30)}
    for session,(participant,label,split,n) in expected.items():
        rows=groups.get(session,[])
        if len(rows)!=n or any((r["participant"],int(r["label"]),r["split"])!=(participant,label,split) for r in rows):
            raise ValueError(f"{session}: expected exactly {n} fresh windows from {participant}, {split}; found {len(rows)}. Do not append duplicate sessions.")
    def vec(r):
        x=np.array([float(r[f"f{i}"]) for i in range(12)])
        if not np.isfinite(x).all():raise ValueError("Nonfinite features")
        return x
    live=AnomalyScorer();live.load()
    scorer=FixedBaseScorer(live.model,a.threshold)
    trace=[]; rejected=0; genuine_checks=0; updates=0
    # Disable persistent history I/O so the live offset is never read or written.
    with patch.object(VerificationGatedRecalibrator,"_load_history",lambda self:None), patch.object(VerificationGatedRecalibrator,"_save_history",lambda self:None):
        recal=VerificationGatedRecalibrator(scorer)
        for r in groups["D01"]:
            x=vec(r);s=scorer.score(x);before=scorer.threshold_offset
            if s>scorer.threshold():
                genuine_checks+=1
                recal.record_window(s,x,True)
                recal.on_cv_result(True,s) # ideal label oracle, not a camera observation
                updates+=int(before!=scorer.threshold_offset)
            trace.append(dict(score=s,offset=float(scorer.threshold_offset),verified=recal.verified_count))
        before=(recal.verified_count,scorer.threshold_offset)
        for r in groups["D02"]:
            x=vec(r);s=scorer.score(x)
            if s>scorer.threshold():
                recal.record_window(s,x,True)
                recal.on_cv_result(False,s) # simulated correct impostor rejection
                rejected+=1
        after=(recal.verified_count,scorer.threshold_offset)
        final_offset=float(scorer.threshold_offset)
        verified=recal.verified_count
    held=groups["D03"]+groups["D04"]
    labels=np.array([int(r["label"]) for r in held])
    scores=np.array([scorer.score(vec(r)) for r in held])
    def evaluate(t):
        flagged=scores>t
        result=metrics(labels,flagged)
        result.update(threshold=t,checks=int(flagged.sum()),genuine_challenge_rate=float(flagged[labels==0].mean()),
                      impostor_challenge_rate=float(flagged[labels==1].mean()))
        return result
    result=dict(scope="Controlled actual offset-updater ablation, fixed base and single-window challenge; ideal label oracle during adaptation, no real paired CV, cooldown, rolling baseline, lockout, or model retraining. Held-out outcomes are Tier 1 flags, not end-to-end authentication.",
                model_sha256=hashlib.sha256(Path(MODEL_FILE).read_bytes()).hexdigest(),
                adaptation_windows=len(groups["D01"]),verified_samples=verified,required_verified=MIN_VERIFIED_SAMPLES,
                genuine_challenges=genuine_checks,offset_updates=updates,final_offset=final_offset,
                rejected_impostor_challenges=rejected,rejected_impostor_state_unchanged=before==after,
                fixed=evaluate(a.threshold),adaptive=evaluate(float(np.clip(a.threshold+final_offset,0,1))),
                interpretation="Insufficient verified anomalies" if verified<MIN_VERIFIED_SAMPLES else "Offset updater reached sample requirement; compare held-out security and genuine challenge rates before claiming benefit.",
                trace=trace)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"drift_summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="trace"},indent=2))
if __name__=="__main__":main()
