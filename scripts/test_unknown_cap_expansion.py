"""Infer an unspecified local sleeve expansion from the distribution of fullness along its opening."""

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
from transfer_sleeve_witnesses import cap_edges


def segment_pairs(raw,caps):
    panels = {s[0]:[] for s,_ in caps}
    torsos = {t[0] for _,t in caps}
    for stitch in raw.stitches:
        for s,t in ((stitch.a,stitch.b),(stitch.b,stitch.a)):
            if s[0] in panels and t[0] in torsos:
                panels[s[0]].append((s,t))
    return [pairs for pairs in panels.values() if len(pairs)>1]


def residual(cut,groups):
    errors,peaks = [],[]
    for group in groups:
        lengths = np.array([(cut.edge(s).length(),cut.edge(t).length()) for s,t in group])
        totals = lengths.sum(axis=0)
        delta = lengths[:,0]/totals[0]-lengths[:,1]/totals[1]
        errors.append(float(abs(delta).sum()/2))
        peaks.append(float(abs(delta).max()*totals[0]))
    return float(np.mean(errors)),max(peaks)


def proportional_amount(cut,groups,caps):
    """Treat the auxiliary sleeve edges as intact rulers for the primary cap."""
    primary = {s for s,t in caps}
    ratios = []
    for group in groups:
        observed = [(cut.edge(s).length(),cut.edge(t).length()) for s,t in group if s in primary]
        auxiliary = [(cut.edge(s).length(),cut.edge(t).length()) for s,t in group if s not in primary]
        if len(observed)!=1 or not auxiliary:
            continue
        obs,body = observed[0]
        aux,aux_body = np.sum(auxiliary,axis=0)
        if min(body,aux)>1e-8:
            ratios.append(obs*aux_body/(body*aux))
    return float(np.clip(np.median(ratios),1.,1.35)) if ratios else 1.


def infer(observed,caps,groups):
    cache = {}
    def at(ratio):
        ratio = round(ratio,6)
        if ratio not in cache:
            if ratio==1.:
                cache[ratio] = (residual(observed,groups)[0] if groups else 0.,1.,0,observed)
            else:
                choices = family(observed,caps,1/ratio,(0,1))
                candidates = [(residual(q,groups)[0] if groups else 0.,ratio,t,q) for t,q in choices.items()]
                cache[ratio] = min(candidates,key=lambda z:(round(z[0],10),round(costs(z[3],caps)["guides"],8),z[2]))
        return cache[ratio]
    keep = at(1.)
    if not groups or residual(observed,groups)[1]<=3.:
        return keep,at
    def pick(values):
        return min((at(float(k)) for k in values),key=lambda v:(round(v[0],10),v[1]))
    coarse = pick(np.linspace(1.,1.35,15))
    fit = pick(np.linspace(max(1.,coarse[1]-.025),min(1.35,coarse[1]+.025),21))
    return fit,at


def case(gid,dataset):
    folder = dataset.joinpath(*gid.split("__"))
    path = folder/(folder.name+"_specification.json")
    source = read(path); target = load_garmentcode(source)
    caps = list(cap_edges(canonical(target)).values())
    groups = segment_pairs(target,caps)
    rows = {}
    for factor in (1.,1.08,1.17,1.26):
        damaged = {0:target} if factor==1. else family(target,caps,factor,(0,1))
        for t,cut in damaged.items():
            incoming = source if factor==1. else native_edges(source,cut)[0]
            observed = load_garmentcode(incoming)
            prediction,at = infer(observed,caps,groups)
            row = rows[f"{factor}/{t}"] = {}
            guard = residual(observed,groups)[1] if groups else None
            ruler = 1. if guard is None or guard<=3. else proportional_amount(observed,groups,caps)
            supplied = observed if factor==1. else family(observed,caps,1/factor,(t,))[t]
            for method,trial in (("estimated",prediction),("keep",at(1.)),("fixed20",at(1.2)),("known_amount",at(factor)),
                                 ("proportional",at(ruler)),("known_amount_anchor",(0.,factor,t,supplied))):
                _,scale,anchor,q = trial
                try:
                    exported = native_edges(incoming,q)[0] if scale!=1. else incoming
                except NonrepresentableBezier as exc:
                    row[method] = dict(estimated=scale,anchor=anchor,pass_geometry=False,failure=str(exc))
                    continue
                length = measure(exported,target,1.)
                boundary = max_difference(load_garmentcode(exported),target)
                row[method] = dict(estimated=scale,anchor=anchor,boundary_mm=boundary,
                                   pass_geometry=bool(length["cap_and_joins"] and boundary<=3.),
                                   max_cap_mm=length["max_cap_error_mm"],lost_joins=length["lost_joins"])
            row["incoming_segment_residual_mm"] = guard
    return {"id":gid,"original":digest(path),"split_panels":len(groups),"rows":rows}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("registration","dataset","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    ids=read(a.registration)["cases"]
    save(a.out/"protocol.json",{"source":digest(Path(__file__)),"roster":digest(a.registration),"ids":ids,
         "hidden_factors":[1.,1.08,1.17,1.26],"anchors":["mid","upper"],"search":[1.,1.35],
         "primary":"all seven inputs recover native boundary and cap lengths within 3 mm with every guarded join",
         "secondary":"within 0.02 in factor on all observations; report all and subdivided openings separately",
         "no_subdivision":"estimator retains observed cut; fixed and supplied amount use geometric anchor ranking"})
    records=[]
    for gid in ids:
        f=a.out/(gid.split("__")[-1]+".json")
        if not f.exists():save(f,case(gid,a.dataset))
        records.append(read(f))
    summary={}
    for group,subset in (("all",records),("subdivided",[r for r in records if r["split_panels"]])):
        summary[group]={"n":len(subset)}
        for m in ("estimated","keep","fixed20","known_amount","proportional","known_amount_anchor"):
            summary[group][m]={"all_geometry":sum(all(x[m]["pass_geometry"] for x in r["rows"].values()) for r in subset),
                               "all_amount":sum(all(abs(x[m]["estimated"]-float(k.split("/")[0]))<=.0200001 for k,x in r["rows"].items()) for r in subset)}
    save(a.out/"summary.json",summary)
