"""Execute drape-derived continuous fullness estimates against intermediate native program targets."""

import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import yaml
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import INTERIOR, native_spec, registered_spec
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import whole_openings
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs, save
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure
from transfer_sleeve_witnesses import cap_edges


def editing_functions(a,gid):
    sid=gid.split("__")[-1];folder=a.dataset.joinpath(*gid.split("__"))
    f=a.references/sid/"gather"/(sid+"_specification.json")
    src=registered_spec(f,native_spec(gid,folder,1.2))
    raw=load_garmentcode(src); caps=list(cap_edges(canonical(raw)).values())
    arm=10*yaml.safe_load((folder/(sid+"_body_measurements.yaml")).read_text())["body"]["arm_length"]
    protocol=read(a.fields/"protocol.json")
    registered_ratios=protocol["ratios"] if gid in protocol["cases"] else ()
    @lru_cache(None)
    def execute(ratio):
        if abs(ratio-1.2)<1e-12:
            spec=src
        else:
            repair,edit=cad_outputs(src,arm,False,ratio,"native")
            base=repair if ratio==1. else edit
            cut,_=whole_openings(raw,load_garmentcode(base),caps,arm,factor=ratio)
            spec=native_edges(base,cut)[0]
        encoded=json.dumps(spec,allow_nan=False,sort_keys=True).encode()
        return json.loads(encoded),hashlib.sha256(encoded).hexdigest()
    @lru_cache(None)
    def target(ratio):
        draft=native_spec(gid,folder,ratio)
        if ratio in registered_ratios:
            path=a.fields/"targets"/sid/f"{ratio:.2f}"/(sid+"_specification.json")
            draft=registered_spec(path,draft)
        return load_garmentcode(draft)
    return execute,target,digest(f)


def grade_tasks(execute,target,value,ratio):
    score={"estimated":value,"joint":False}
    if value is None:
        return score
    for task,m in (("repair",1.),("edit",1.1)):
        spec,sha=execute(value*m)
        ref=target(ratio*m)
        grade=measure(spec,ref,1.)
        grade["boundary_mm"]=max_difference(load_garmentcode(spec),ref)
        grade["pass"]=bool(grade["cap_and_joins"] and grade["boundary_mm"]<=3.)
        score[task]=dict(grade,sha256=sha)
    score["joint"]=score["repair"]["pass"] and score["edit"]["pass"]
    return score


def case(a,gid):
    sid=gid.split("__")[-1]
    execute,target,source_hash=editing_functions(a,gid)
    predictions=read(a.estimates/(sid+".json"))
    original=read(a.fields/(sid+".json"))
    if gid!=predictions["id"] or gid!=original["id"] or predictions["predictions"].keys()!=original["predictions"].keys():
        raise ValueError("Mismatched observations")
    rows={}
    for key,est in predictions["predictions"].items():
        ratio=float(key.split("/")[0])
        if ratio not in INTERIOR:continue
        row=rows[key]={}
        if est is None or original["predictions"][key] is None:
            row["unavailable"]=True
            continue
        if any(est[k]!=v for k,v in original["predictions"][key].items()):
            raise ValueError("Archived field predictions changed")
        for method in ("nearest","midpoint","projected","calibrated","supplied"):
            value=ratio if method=="supplied" else est.get(method)
            row[method]=grade_tasks(execute,target,value,ratio)
    if len(rows)!=12:raise ValueError("Expected three intermediate targets with four comparisons each")
    return dict(id=gid,cut=source_hash,predictions=digest(a.estimates/(sid+".json")),rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","estimates","fields","references","out"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args();ids=read(a.fields/"protocol.json")["cases"]
    save(a.out/"protocol.json",{"scorer":digest(Path(__file__)),"ids":ids,
         "estimated":digest(a.estimates/"summary.json"),"field":digest(a.fields/"summary.json"),
         "primary":"both emitted native patterns pass boundary and cap error <=3mm and retain guarded joins",
         "task":"registered 1.20 input, intermediate draped target, followed by a 10 percent increase"})
    results=[]
    for gid in ids:
        f=a.out/(gid.split("__")[-1]+".json")
        if not f.exists():save(f,case(a,gid))
        results.append(read(f))
    totals={}
    for m in ("nearest","midpoint","projected","calibrated","supplied"):
        per_design=[sum(v.get(m,{}).get("joint",False) for v in x["rows"].values()) for x in results]
        totals[m]={"comparisons":sum(per_design),"complete_designs":sum(v==12 for v in per_design),
                   "per_design":per_design}
    save(a.out/"summary.json",{"n":len(ids),"comparisons":12*len(ids),"methods":totals})
