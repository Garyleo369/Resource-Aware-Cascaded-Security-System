"""Local resource microbenchmark: every-window CV versus triggered CV."""
import argparse, csv, json, os, platform, threading, time
from pathlib import Path
import numpy as np
import psutil
from cascaded_auth.ksd import AnomalyScorer
from cascaded_auth.cv_check import _get_insightface_app, collect_face_embeddings

OUT = Path("research_tests/results")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["ksd","always_cv","cascade"], required=True)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--interval", type=float, default=5)
    p.add_argument("--threshold", type=float, default=.18)
    p.add_argument("--trial", required=True)
    a = p.parse_args()
    if a.seconds < 2 or a.interval <= 0 or not 0 <= a.threshold <= 1:
        p.error("Invalid duration, interval or threshold")
    if not a.trial.isalnum(): p.error("Use an alphanumeric trial ID")
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"resources_{a.mode}_{a.trial}.json"
    if target.exists(): raise FileExistsError("Use unique trial ID")
    if a.mode != "ksd" and input("Webcam will activate locally. Consent obtained? Type YES: ").strip().upper() != "YES": return
    with (OUT/"typing.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if not rows: raise ValueError("No test features")
    x = np.array([[float(r[f"f{i}"]) for i in range(12)] for r in rows])
    scorer = AnomalyScorer(); scorer.load()
    if a.mode != "ksd" and _get_insightface_app() is None:
        raise RuntimeError("InsightFace unavailable")
    process = psutil.Process(os.getpid())
    samples = []; stop = threading.Event()
    def sample():
        process.cpu_percent(None)
        while not stop.wait(1):
            samples.append((process.cpu_percent(None),process.memory_info().rss/2**20))
    sampler = threading.Thread(target=sample,daemon=True)
    start = time.perf_counter(); sampler.start()
    windows = checks = frames = empty = 0
    cv_seconds = 0.; scoring_ms = []
    try:
        while time.perf_counter()-start < a.seconds:
            tick = time.perf_counter()
            raw = float(scorer.model.score_samples([x[windows%len(x)]])[0])
            score = float(1/(1+np.exp(10*(raw-scorer.model.offset_))))
            scoring_ms.append((time.perf_counter()-tick)*1000); windows += 1
            if a.mode == "always_cv" or (a.mode == "cascade" and score >= a.threshold):
                before = time.perf_counter()
                embeddings,_ = collect_face_embeddings(duration_secs=3.0,fps=6.0)
                cv_seconds += time.perf_counter()-before
                checks += 1; frames += len(embeddings); empty += int(not embeddings)
            time.sleep(max(0,min(a.interval-(time.perf_counter()-tick),a.seconds-(time.perf_counter()-start))))
    finally:
        stop.set(); sampler.join()
    elapsed = time.perf_counter()-start
    if not samples: raise RuntimeError("No resource samples")
    result = dict(mode=a.mode,trial=a.trial,elapsed_s=elapsed,windows=windows,cv_calls=checks,
                  face_embeddings_extracted=frames,zero_frame_checks=empty,cv_call_wall_seconds=cv_seconds,
                  mean_cpu_pct=float(np.mean([s[0] for s in samples])),peak_cpu_pct=max(s[0] for s in samples),
                  mean_rss_mib=float(np.mean([s[1] for s in samples])),peak_rss_mib=max(s[1] for s in samples),
                  mean_ksd_scoring_ms=float(np.mean(scoring_ms)),interval=a.interval,threshold=a.threshold,
                  platform=platform.platform(),note="Every-window CV, not continuous camera; CV call time is not exact sensor duty cycle. CPU can exceed 100% across cores. Face extraction only; no authentication decisions or energy measurement. No warm-up cost included for CV initialization.")
    target.write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
if __name__ == "__main__": main()
