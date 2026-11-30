"""Measure identification sets for cap expansion and separate anchor choice from thresholding."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import save
from select_native_cap_anchor import costs, family
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure
from test_unknown_cap_expansion import residual, segment_pairs
from transfer_sleeve_witnesses import cap_edges


def profile(observed,caps,groups):
    rows = []
    for percent in range(36):
        factor = 1+percent/100
        cuts = family(observed,caps,1/factor,(0,1)) if percent else {0:observed,1:observed}
        for anchor,cut in cuts.items():
            error,peak = residual(cut,groups) if groups else (0.,0.)
            geometry = costs(cut,caps)
            rows.append(dict(percent=percent,anchor=anchor,error=error,peak=peak,**geometry))
    return rows


def summarize(profile_rows, actual_percent, actual_anchor):
    admissible = [x for x in profile_rows if x["peak"]<=3.]
    def fraction(x):
        return round(x["error"],10),round(x["guides"],8),round(x["seams"],8),x["percent"],x["anchor"]
    def geometric(x):
        return round(x["guides"],8),round(x["seams"],8),x["percent"],x["anchor"]
    by_fraction = min(profile_rows,key=fraction)
    choices = {"fraction_min":by_fraction,
               "fraction_given_anchor":min((x for x in profile_rows if x["anchor"]==actual_anchor),key=fraction),
               "geometric":min(profile_rows,key=geometric),
               "admissible_geometry":min(admissible,key=geometric) if admissible else by_fraction}
    values = sorted({x["percent"] for x in admissible})
    info = {"values":values,"truth_in_set":actual_percent in values,
            "truth_anchor_in_set":any(x["percent"]==actual_percent and x["anchor"]==actual_anchor for x in admissible)}
    return choices,info


def case(gid,dataset):
    folder=dataset.joinpath(*gid.split("__"));path=folder/(folder.name+"_specification.json")
    source=read(path);native=load_garmentcode(source);caps=list(cap_edges(canonical(native)).values())
    groups=segment_pairs(native,caps);rows={}
    for percent in (0,8,17,26):
        factor=1+percent/100
        incoming={0:native} if not percent else family(native,caps,factor,(0,1))
        for anchor,damaged in incoming.items():
            spec=source if not percent else native_edges(source,damaged)[0]
            observed=load_garmentcode(spec)
            profile_rows=profile(observed,caps,groups)
            choices,info=summarize(profile_rows,percent,anchor)
            row=rows[f"{percent}/{anchor}"]={"set":info,"methods":{}}
            for name,best in choices.items():
                p,t=best["percent"],best["anchor"]
                cut=family(observed,caps,1/(1+p/100),(t,))[t] if p else observed
                m=row["methods"][name]={"percent":p,"anchor":t,"pass":False}
                try:
                    export=native_edges(spec,cut)[0] if p else spec
                except NonrepresentableBezier as e:
                    m["failure"]=str(e)
                    continue
                m["boundary_mm"]=max_difference(load_garmentcode(export),native)
                m["pass"]=bool(measure(export,native,1.)["cap_and_joins"] and m["boundary_mm"]<=3.)
    return {"id":gid,"source":digest(path),"split":bool(groups),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","dataset","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();ids=read(a.registration)["cases"]
    save(a.out/"protocol.json",{"roster":digest(a.registration),"scorer":digest(Path(__file__)),
         "grid":"0 to 35 percent by 1 percentage point; both inverse placements",
         "admissible":"maximum per-segment mismatch at most 3 mm; no subdivisions leave all values admissible",
         "primary":"true magnitude in the finite set on every history, together with its cardinality",
         "controls":"unthresholded fraction score, supplied anchor, flat geometric ranking, geometry ranking within set"})
    xs=[]
    for gid in ids:
        f=a.out/(gid.split("__")[-1]+".json")
        if not f.exists():save(f,case(gid,a.dataset))
        xs.append(read(f))
    total={}
    for label,group in (("all",xs),("split",[x for x in xs if x["split"]])):
        r=total[label]={"n":len(group)}
        if not group:continue
        rows=[row for x in group for row in x["rows"].values()]
        r["all_covered"]=sum(all(s["set"]["truth_in_set"] for s in x["rows"].values()) for x in group)
        r["median_cardinality"]=float(np.median([len(s["set"]["values"]) for s in rows]))
        r["all_geometry"]={m:sum(all(s["methods"][m]["pass"] for s in x["rows"].values()) for x in group)
                           for m in rows[0]["methods"]}
    save(a.out/"summary.json",total)
