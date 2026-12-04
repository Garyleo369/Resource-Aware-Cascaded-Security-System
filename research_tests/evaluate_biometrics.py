"""Explicit webcam trials using current ArcFace verifier; save outcomes only."""
import argparse,csv,time
from pathlib import Path
from cascaded_auth.cv_check import verify_face_session
def main():
    p=argparse.ArgumentParser();p.add_argument("--participant",required=True);p.add_argument("--session",required=True);p.add_argument("--label",type=int,choices=[0,1],required=True);p.add_argument("--trials",type=int,default=10);a=p.parse_args()
    if input("Consent obtained and ethics requirements met? Type YES: ")!="YES":return
    out=Path("research_tests/results");out.mkdir(parents=True,exist_ok=True)
    for i in range(a.trials):
        input(f"Trial {i+1}: position participant before webcam; Enter to start")
        t=time.perf_counter();r=verify_face_session();elapsed=time.perf_counter()-t
        with (out/"face.csv").open("a",newline="") as f:
            w=csv.writer(f)
            if f.tell()==0:w.writerow(["participant","session","label","reject","distance","frames","error","seconds"])
            w.writerow([a.participant,a.session,a.label,int(not r.get("match",False)),r.get("face_dist"),r.get("n_frames"),r.get("error"),elapsed])
        print("Trial recorded")
if __name__=="__main__":main()
