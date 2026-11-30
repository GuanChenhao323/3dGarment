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
from trace_draped_seams import extract_curves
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
                errors={"primary":[],"cross":[]}
                for k in sorted(keys):
                    ref=traces["target",j,"repair"][k]
                    expected=register(ref,traces["target",j,"edit"][k])[0]-ref[1]
                    base=register(ref,traces[arm,repeat,"repair"][k])[0]
                    edit=register(ref,traces[arm,repeat,"edit"][k])[0]
                    errors["primary" if k in primary else "cross"].append(
                        float(np.mean(np.square(np.linalg.norm(edit-base-expected,axis=1)))))
                r[arm]={label:float(np.sqrt(np.mean(vals))) for label,vals in
                        (("primary_rms_mm",errors["primary"]),("cross_rms_mm",errors["cross"]),
                         ("all_rms_mm",errors["primary"]+errors["cross"])) if vals}
    return {"complete":True,"n_seams":len(keys),"n_cross":len(keys-primary),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    save(a.out,dict(score(a.study),study=digest(a.study/"summary.json"),scorer=digest(Path(__file__))))
