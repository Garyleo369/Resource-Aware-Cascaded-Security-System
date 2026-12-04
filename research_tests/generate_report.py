import csv,json
from pathlib import Path
from research_tests.metrics import metrics
def main():
    p=Path("research_tests/results/face.csv")
    rows=list(csv.DictReader(p.open(newline="")))
    result=metrics([int(r["label"]) for r in rows],[int(r["reject"]) for r in rows])
    result.update(trials=len(rows),errors=sum(bool(r["error"]) for r in rows),mean_seconds=sum(float(r["seconds"]) for r in rows)/len(rows))
    Path("research_tests/results/face_summary.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
