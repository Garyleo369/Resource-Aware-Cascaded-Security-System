"""Exploratory score replay; not a live biometric or deployment benchmark."""
import argparse
import csv
import json
from collections import deque
from pathlib import Path
import numpy as np
from research_tests.metrics import metrics

OUT = Path("research_tests/results")

def load_scores(path, split):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    if not rows or {int(r["label"]) for r in rows} != {0, 1}:
        raise ValueError("Both genuine and impostor windows are required")
    for r in rows:
        r["anomaly_score"] = float(r["anomaly_score"])
        if not 0 <= r["anomaly_score"] <= 1:
            raise ValueError("Invalid score")
    return rows

def replay(rows, threshold, count=1, adaptive=False, measured=False):
    """Independent session replay. Decisions are window-level, no persistent lock."""
    history = deque(maxlen=3)
    verified = deque(maxlen=30)
    offset = 0.0
    previous = None
    flags, reject, labels, offsets = [], [], [], []
    checks = errors = updates = 0
    for r in rows:
        session = (r["participant"], r["session"])
        if session != previous:
            history.clear()
            previous = session
        y = int(r["label"])
        s = float(r["anomaly_score"])
        t = float(np.clip(threshold + offset, 0.0, 1.0))
        anomaly = s >= t
        history.append(anomaly)
        fire = s > .85 or (anomaly and sum(history) >= count)
        denied = False
        if fire:
            checks += 1
            if measured:
                value = r.get("cv_match", "")
                if str(value) not in ("0", "1"):
                    raise ValueError("Measured replay requires cv_match=0/1 for every triggered window")
                matched = str(value) == "1"
            else:
                matched = y == 0  # explicitly ideal oracle; not an ArcFace measurement
            denied = not matched
            if matched:
                history.clear()
                if adaptive:
                    verified.append(s)
                    if len(verified) == 30:
                        delta = float(np.clip((np.mean(verified)-t)*.5, -.01, .01))
                        new = float(np.clip(offset + delta, -.15, .15))
                        updates += int(new != offset)
                        offset = new
        labels.append(y); flags.append(fire); reject.append(denied); offsets.append(offset)
    result = metrics(labels, reject)
    result.update(windows=len(rows), checks=checks, check_rate=checks/len(rows),
                  genuine_challenge_rate=sum(f and y==0 for f,y in zip(flags,labels))/labels.count(0),
                  impostor_challenge_rate=sum(f and y==1 for f,y in zip(flags,labels))/labels.count(1),
                  threshold=threshold, anomalies_required=count, adaptive=adaptive,
                  verified_samples=len(verified), offset_updates=updates, final_offset=offset,
                  estimated_camera_seconds=checks*3,
                  cv_mode="measured paired outcomes" if measured else "ideal label oracle")
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",default=str(OUT/"scored_typing.csv"))
    p.add_argument("--split",default="test",choices=["calibration","test"])
    p.add_argument("--measured",action="store_true")
    a=p.parse_args()
    rows=load_scores(a.input,a.split)
    results=[replay(rows,t,k,measured=a.measured) for t in (.10,.15,.18,.20,.22,.25301328279163365,.45) for k in (1,2)]
    report={"scope":"Exploratory fixed-score window replay; test split already inspected; no independent validation. No timestamps, cooldown, warm-up, dynamic rolling threshold or persistent locking. Assumed 3 s/check is not measured camera time.", "split":a.split,"results":results}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"cascade_replay.json").write_text(json.dumps(report,indent=2))
    print("Threshold  Gate  FAR      FRR      Checks")
    for r in results:
        print(f'{r["threshold"]:.3f}      {r["anomalies_required"]}/3   {r["FAR"]:7.1%}  {r["FRR"]:7.1%}  {r["checks"]}/{r["windows"]}')
    print(report["scope"])
if __name__=="__main__":main()
