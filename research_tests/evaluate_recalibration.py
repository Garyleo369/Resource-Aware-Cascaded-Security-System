"""Score-only ablation of bounded adaptation; not the live model retrainer."""
import argparse
import json
from research_tests.evaluate_cascade import OUT, load_scores, replay

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default=str(OUT/"scored_typing.csv"))
    p.add_argument("--split",choices=["calibration","test"],default="test")
    p.add_argument("--threshold",type=float,default=.18)
    p.add_argument("--measured",action="store_true",help="Require per-window paired cv_match outcomes")
    a=p.parse_args()
    if not 0<=a.threshold<=1:p.error("threshold must be in [0,1]")
    rows=load_scores(a.input,a.split)
    fixed=replay(rows,a.threshold,2,False,a.measured)
    adaptive=replay(rows,a.threshold,2,True,a.measured)
    report={"scope":"Exploratory score-only fixed-base replay with bounded offsets, not full live recalibrator; no cooldown/timestamps, no model retraining. Preserve input chronological order. No repeated or fabricated samples.",
            "fixed":fixed,"adaptive":adaptive,
            "interpretation":"Insufficient verified samples to test adaptation" if adaptive["verified_samples"]<30 else "Updates permitted; compare FAR and genuine challenge rate on fresh held-out sessions before claiming benefit."}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"recalibration_replay.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
