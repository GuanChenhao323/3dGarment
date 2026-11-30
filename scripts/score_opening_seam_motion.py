"""Track the actual change of named sleeve seam curves from repair to a 10% edit."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from native_stitch_indices import load_indexed_native
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import save
from trace_draped_edit_displacement import register, sample
from trace_draped_seams import extract_curves, read_obj
from transfer_sleeve_witnesses import cap_edges


def load_curves(study,task,arm,j,sid):
    folder=study/task/arm
    spec=folder/(sid+"_specification.json")
    record=read(folder/str(j)/"result.json")
    if record["protocol"]["pattern"]!=digest(spec) or record["protocol"]["repeat"]!=j:
        raise ValueError("Different material trace inputs")
    if record.get("failure"):
        return {},set(),set()
    mesh=Path(record["drape"]["final_mesh"])
    pattern,index=load_indexed_native(spec)
    caps=list(cap_edges(canonical(pattern)).values())
    primary={tuple(sorted((s,t))) for s,t in caps}
    sleeves={s[0] for s,t in caps}; torsos={t[0] for s,t in caps}
    curves=extract_curves(mesh.parent,sid,include_rest=True)
    out={}; expected=set()
    for k,st in index.items():
        if any(s[0] in sleeves and t[0] in torsos for s,t in ((st.a,st.b),(st.b,st.a))):
            key=tuple(sorted((st.a,st.b)));expected.add(key)
            if k in curves:out[key]=sample(*curves[k])
    return out,expected,primary


def score(study):
    sid=read(study/"protocol.json")["id"].split("__")[-1]
    traces={}; keys=None;primary=None; missing={}
    for arm in ("target","previous","connected"):
        for j in range(2):
            for task in ("repair","edit"):
                curves,want,main=load_curves(study,task,arm,j,sid)
                if keys is None:keys,primary=want,main
                if keys!=want or main!=primary or len(curves)!=len(want) or not want:
                    missing[f"{arm}/{j}/{task}"]={"expected":len(want),"usable":len(curves)}
                traces[arm,j,task]=curves
    if missing:
        return {"complete":False,"missing":missing}
    rows={}
    for j in range(2):
        for i in range(2):
            r=rows[f"{j}/{i}"]={}
            for arm,repeat in (("previous",i),("connected",i),("target_repeat",1-j)):
                source = "target" if arm=="target_repeat" else arm
                errors={"primary":[],"cross":[]}
                for k in sorted(keys):
                    ref=traces["target",j,"repair"][k]
                    expected=register(ref,traces["target",j,"edit"][k])[0]-ref[1]
                    base=register(ref,traces[source,repeat,"repair"][k])[0]
                    edit=register(ref,traces[source,repeat,"edit"][k])[0]
                    errors["primary" if k in primary else "cross"].append(
                        float(np.mean(np.square(np.linalg.norm(edit-base-expected,axis=1)))))
                r[arm]={label:float(np.sqrt(np.mean(vals))) for label,vals in
                        (("primary_rms_mm",errors["primary"]),("cross_rms_mm",errors["cross"]),
                         ("all_rms_mm",errors["primary"]+errors["cross"])) if vals}
    return {"complete":True,"n_seams":len(keys),"n_cross":len(keys-primary),"rows":rows}


def marker_motion(study):
    """Use labelled vertex centroids even when a segment is represented by a single point."""
    sid=read(study/"protocol.json")["id"].split("__")[-1]
    motions={}; counts={}; primary=None; expected=None
    for arm in ("target","previous","connected"):
        for j in range(2):
            centers={}
            for task in ("repair","edit"):
                folder=study/task/arm
                spec=folder/(sid+"_specification.json")
                r=read(folder/str(j)/"result.json")
                if r["protocol"]["pattern"]!=digest(spec) or r["protocol"]["repeat"]!=j:
                    raise ValueError("Different simulation inputs")
                if r.get("failure"):return {"complete":False,"failure":r["failure"]}
                mesh=Path(r["drape"]["final_mesh"])
                pts,_=read_obj(mesh)
                labels=[set(line.split(",")) for line in (mesh.parent/(sid+"_sim_segmentation.txt")).read_text().splitlines()]
                if len(labels)!=len(pts):raise ValueError("Segmentation and native mesh differ")
                pattern,index=load_indexed_native(spec)
                caps=list(cap_edges(canonical(pattern)).values())
                main={tuple(sorted((s,t))) for s,t in caps}
                if primary is not None and main!=primary:raise ValueError("Primary stitch topology changed")
                primary=main
                sleeves={s[0] for s,t in caps};torso={t[0] for s,t in caps}
                centers[task]={}; counts[f"{arm}/{j}/{task}"]={}
                for k,st in index.items():
                    if not any(s[0] in sleeves and t[0] in torso for s,t in ((st.a,st.b),(st.b,st.a))):continue
                    key=tuple(sorted((st.a,st.b)))
                    tag="stitch_"+str(k)
                    selected=pts[[tag in v for v in labels]]
                    if not len(selected):return {"complete":False,"missing":[arm,j,task,k]}
                    counts[f"{arm}/{j}/{task}"][str(key)]=len(selected)
                    centers[task][key]=selected.mean(axis=0)
                keys=set(centers[task])
                if expected is not None and keys!=expected:raise ValueError("Sleeve topology changed")
                expected=keys
            motions[arm,j]={k:centers["edit"][k]-v for k,v in centers["repair"].items()}
    rows={}
    for j in range(2):
        for i in range(2):
            row=rows[f"{j}/{i}"]={}
            for arm,repeat in (("previous",i),("connected",i),("target_repeat",1-j)):
                source = "target" if arm=="target_repeat" else arm
                errors={k:float(np.sum((motions[source,repeat][k]-v)**2)) for k,v in motions["target",j].items()}
                row[arm]={label:float(np.sqrt(np.mean([errors[k] for k in group]))) for label,group in
                          (("all",expected),("primary",primary),("cross",expected-primary)) if group}
    return {"complete":True,"marker_counts":counts,"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--marker-centers",action="store_true",help="Compare motion of labelled vertex centroids at each named join.")
    a=p.parse_args()
    result=marker_motion(a.study) if a.marker_centers else score(a.study)
    save(a.out,dict(result,marker_centers=a.marker_centers,study=digest(a.study/"summary.json"),scorer=digest(Path(__file__))))
