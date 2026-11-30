"""Match physical skirt footprints to independently simulated 3x and 4x paper candidates."""

import argparse
from math import pi
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save
from test_sewn_skirt_area import ANCHORS, MEASUREMENTS


def evaluate(root, out):
    designs=[]
    for name,_,_,percent in MEASUREMENTS:
        sim={g:read(root/(name.lower()+"_"+str(g))/"result.json") for g in (2,3,4)}
        flat={g:(62.*g)**2/(4*pi) for g in (2,3,4)}
        areas={g:sim[g]["final"]["area_cm2"] for g in sim}
        physical={g:flat[g]*percent[g-2]/100 for g in sim}
        quality={}
        for g,record in sim.items():
            report=record["run"]
            q=report["penetration"]
            quality[g]=report["static_frame"] is not None and report["seam_alignment_max_mm"]<=3 and all(
                q[k]==0 for k in ("self_intersecting_edges","body_vertices_beyond_margin","body_edge_midpoints_beyond_margin"))
        rows=[]
        for truth in (3,4):
            normalized=ANCHORS[name][truth-3]
            predictions={}
            for rule,observed,refs in (("flat",physical[truth],flat),("simulated",physical[truth],areas),
                                       ("calibrated",normalized,{g:v/areas[2] for g,v in areas.items()})):
                c={g:abs(observed-refs[g]) for g in (3,4)}
                predictions[rule]=min(c,key=c.get) if c[3]!=c[4] else None
            rows.append({"truth":truth,"choices":predictions})
        designs.append({"fabric":name,"simulated_cm2":areas,"physical_cm2":physical,"quality":quality,"rows":rows})
    counts={k:sum(r["choices"][k]==r["truth"] for d in designs for r in d["rows"]) for k in ("flat","simulated","calibrated")}
    strict={k:sum(r["choices"][k]==r["truth"] and all(d["quality"][g] for g in ratios)
                  for d in designs for r in d["rows"]) for k,ratios in (("simulated",(3,4)),("calibrated",(2,3,4)))}
    save(out,{"source":digest(Path(__file__)),"designs":designs,"correct":counts,"assembly_and_correct":strict})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    evaluate(a.study,a.out)
