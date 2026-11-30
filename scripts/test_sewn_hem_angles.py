"""Identify gather from a held-out published skirt length using hem-angle measurements."""
import csv
import sys

import numpy as np


# Ayada & Niwa (1990), Fig. 10, p. 318. Raster crop of PDF page 6
# at 3.25 px/pt, PyMuPDF clip (225,175,478,349) in page coordinates.
# Vertical pixel bands for G1/G2/G3 (=1.81/1.16/0.52 as defined there).
# Overlapping series retain the entire plausible cluster rather than imposing rank.
PIXELS = {
    "H1":{40:((284,284),(191,191),(105,105)),50:((232,232),(144,144),(104,104)),
          60:((169,169),(100,110),(100,110)),70:((86,105),(86,105),(86,105))},
    "H2":{40:((431,431),(258,258),(86,86)),50:((361,361),(205,205),(74,74)),
          60:((287,287),(174,174),(94,94)),70:((230,230),(99,112),(99,112))},
}
# Tick marks on the common vertical scale, read in the same crop coordinates.
SLOPE,INTERCEPT=np.polyfit([86,159,233,304,377],[90,85,80,75,70],1)


def angles(finish,length,epsilon):
    z=np.array(PIXELS[finish][length],dtype=float)[:,::-1]*SLOPE+INTERCEPT
    return z+np.array([-epsilon,epsilon])


def guarantee(obs,targets,others):
    # Each distance envelope is piecewise linear. Changes of slope occur
    # at an endpoint, its zero, or a midpoint between two endpoints.
    lo,hi=obs
    points=np.r_[targets.ravel(),others.ravel()]
    breaks=np.clip(np.r_[lo,hi,points,((points[:,None]+points)/2).ravel()],lo,hi)
    closest=np.min([np.maximum.reduce([np.zeros_like(breaks),a-breaks,breaks-b]) for a,b in others],axis=0)
    farthest=np.min([np.maximum(abs(breaks-a),abs(breaks-b)) for a,b in targets],axis=0)
    return float(np.min(closest-farthest))


def rows():
    for length in (50,60):
        for finish,other in (("H1","H2"),("H2","H1")):
            for epsilon in (0,.5):
                readings=angles(finish,length,epsilon)
                both=np.stack([(angles(f,length-10,epsilon)+angles(f,length+10,epsilon))/2 for f in (finish,other)])
                for source,refs in ((finish,both[:1]),(other,both[1:]),
                                    ("pooled",both),("mean",both.mean(axis=0,keepdims=True))):
                    for cls,obs in enumerate(readings):
                        centers=refs.mean(axis=2)
                        scores=np.min(abs(centers-obs.mean()),axis=0)
                        wrong=[i for i in range(3) if i!=cls]
                        nominal=float(min(scores[wrong])-scores[cls])
                        margin=min(guarantee(obs,refs[:,cls],refs[:,j]) for j in wrong)
                        nearest=int(np.argmin(abs(centers[:,cls]-obs.mean())))
                        yield [length,finish,source,cls+1,epsilon,obs.mean(),
                               centers[nearest,cls],nominal,margin,int(nominal>1e-8),int(margin>1e-8)]


if __name__=="__main__":
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(("length_cm","query_finish","reference_finish","gather_class","epsilon_deg","query_deg",
                "reference_deg","nominal_margin_deg","worst_margin_deg","hit","certified"))
    w.writerows(rows())
