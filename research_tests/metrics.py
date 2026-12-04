import numpy as np

def metrics(labels, reject):
    y = np.asarray(labels, dtype=int)
    r = np.asarray(reject, dtype=bool)
    if y.shape != r.shape or not np.isin(y, [0,1]).all() or set(y) != {0,1}:
        raise ValueError("Need aligned genuine (0) and impostor (1) observations")
    tp = int(np.sum((y == 1) & r))
    fn = int(np.sum((y == 1) & ~r))
    fp = int(np.sum((y == 0) & r))
    tn = int(np.sum((y == 0) & ~r))
    return dict(TP=tp,FN=fn,FP=fp,TN=tn,FAR=fn/(fn+tp),FRR=fp/(fp+tn),accuracy=(tp+tn)/len(y))
