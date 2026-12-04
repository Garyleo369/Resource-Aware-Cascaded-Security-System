"""Opt-in terminal typing capture. No global listener, raw text or facial data saved."""
import argparse, csv, time
from pathlib import Path
from cascaded_auth.ksd import WINDOW, extract_features

def main():
    import msvcrt
    p=argparse.ArgumentParser()
    p.add_argument("--participant",required=True,help="Pseudonymous ID")
    p.add_argument("--session",required=True)
    p.add_argument("--label",type=int,choices=[0,1],required=True)
    p.add_argument("--split",choices=["calibration","test"],required=True)
    p.add_argument("--windows",type=int,default=20)
    a=p.parse_args()
    if a.windows<1: p.error("windows must be positive")
    if input("Participant consent obtained and ethics requirements met? Type YES: ")!="YES": return
    # Windows console cannot measure key release; use focused Tkinter instead.
    import tkinter as tk
    root=tk.Tk(); root.title("Consented typing research")
    tk.Label(root,text="Type freely in the box. Only timing features are saved.").pack()
    box=tk.Text(root,width=65,height=8); box.pack()
    status=tk.Label(root,text="0 windows"); status.pack()
    events=[]; pressed={}; last=None; rows=[]
    def down(e):
        pressed.setdefault(e.keycode,time.perf_counter())
    def up(e):
        nonlocal last
        end=time.perf_counter()
        start=pressed.pop(e.keycode,None)
        if start is None:return
        if last is not None: events.append(("",end-start,max(0,start-last)))
        last=end
        if len(events)==WINDOW:
            rows.append(extract_features(events)); events.clear()
            status.config(text=f"{len(rows)}/{a.windows} windows")
            if len(rows)>=a.windows: root.quit()
    box.bind("<KeyPress>",down); box.bind("<KeyRelease>",up); box.focus_set()
    root.mainloop(); root.destroy()
    if not rows: return
    out=Path("research_tests/results");out.mkdir(parents=True,exist_ok=True)
    with (out/"typing.csv").open("a",newline="") as f:
        w=csv.writer(f)
        if f.tell()==0:w.writerow(["participant","session","label","split"]+[f"f{i}" for i in range(12)])
        for v in rows:w.writerow([a.participant,a.session,a.label,a.split,*v])
    print(f"Saved {len(rows)} timing windows locally.")
if __name__=="__main__":main()
