"""Choose a local depth reading on native references and evaluate another initial perturbation."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


OFFSETS = ((0,0),(0,1),(0,-1),(1,0),(-1,0))
SEEDS = (101,211,307)


def measurements(image):
    y,x = np.mgrid[8:image.shape[0]-8:16,8:image.shape[1]-8:16]
    windows = sliding_window_view(image,(7,7))
    values = []
    for dy,dx in OFFSETS:
        patch = windows[y+dy-3,x+dx-3].reshape(-1,49)
        vals = np.median(patch,axis=1)
        vals[np.min(patch,axis=1)<=0] = np.nan
        values.append(vals)
    return np.column_stack([y.ravel(),x.ravel()]),np.stack(values)


def reference_stats(refs):
    lo,hi,mid = refs.min(axis=1),refs.max(axis=1),np.median(refs,axis=1)
    gap = np.maximum(lo[1]-hi[0],lo[0]-hi[1])
    return lo,hi,mid,gap


def evaluate(images):
    from score_diana_visible_edits import scores
    values = {}
    for k,im in images.items():
        coords,values[k] = measurements(im)
    out = []
    for seed in SEEDS:
        train = [s for s in SEEDS if s!=seed]
        refs = np.stack([np.concatenate([values["target"+tag,s] for s in train]) for tag in "AB"])
        eligible = np.isfinite(refs).all(axis=(0,1))
        if not eligible.any():
            raise ValueError("no jointly visible reference patch")
        _,_,mid,gap = reference_stats(refs)
        for method,contrast in (("interval",gap),("centers",abs(mid[1]-mid[0]))):
            idx = int(np.argmax(np.where(eligible,contrast,-np.inf)))
            for quantum in (0,5):
                rd = refs[:,:,idx].copy()
                if quantum:
                    rd = quantum*np.rint(rd/quantum)
                lo,hi,center,margin = reference_stats(rd)
                order = np.sign(center[1]-center[0])
                closest = (hi[0]+lo[1])/2 if order>0 else (hi[1]+lo[0])/2
                cut = closest if method=="interval" else center.mean()
                for t,tag in enumerate("AB"):
                    for label,n in (("native","target"+tag),("decoded","decoded"+tag),("common","geometryOnly"),
                                    ("swapped","decoded"+"AB"[1-t])):
                        z = values[n,seed][:,idx].copy()
                        if quantum:
                            z = quantum*np.rint(z/quantum)
                        signed = (2*t-1)*order*(z-cut)
                        available = np.isfinite(z) & (order!=0) & (method!="interval" or margin>0)
                        out.append(dict(seed=seed,history=tag,query=label,rule=method,quantum=quantum,
                                        center_yx=coords[idx].tolist(),reference_score=float(contrast[idx]),
                                        bands=np.column_stack([lo,hi]).tolist(),reference_gap=float(margin),
                                        available=bool(available[0]),hit=bool(available[0] and signed[0]>0),
                                        stable=bool(np.all(available & (signed>0))),
                                        inside=bool(np.isfinite(z[0]) and lo[t]<=z[0]<=hi[t])))
        for n in ("targetA","targetB","decodedA","decodedB","geometryOnly"):
            ds = []
            for dy,dx in OFFSETS:
                q = np.roll(images[n,seed],(dy,dx),axis=(0,1))
                ds.append(np.mean([scores(q,[images["targetA",s],images["targetB",s]]) for s in train],axis=0))
            ds = np.stack(ds)
            for t,tag in enumerate("AB"):
                if n=="target"+"AB"[1-t]:
                    continue
                label = ("native" if n.startswith("target") else "common" if n=="geometryOnly" else
                         "decoded" if n=="decoded"+tag else "swapped")
                for q,k in ((0,1),(5,2)):
                    margin=ds[:,1-t,k]-ds[:,t,k]
                    out.append(dict(seed=seed,history=tag,query=label,rule="full",quantum=q,available=True,
                                    hit=bool(margin[0]>0),stable=bool(np.all(margin>0))))
    return out
