"""Does undoing suspected cap damage before imposing equality better recover an independent plain draft?"""

import argparse
from pathlib import Path

import numpy as np
import yaml
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import NonrepresentableBezier, native_edges
from fit_sleeve_length_interval import choose_equalization_order, fit_length_interval
from fit_whole_sleeve_opening import segment_fraction_error, whole_openings
from localize_sleeve_damage import digest
from probe_cap_placement_evidence import native_draft
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs, save as record_json
from score_repair_geometry import samples
from select_native_cap_anchor import costs, family
from sewable.core.pattern import load_garmentcode
from test_cap_placement_recovery import propose
from test_three_sleeve_actions import measure
from transfer_sleeve_witnesses import cap_edges


def compatible(p, q):
    return p.panels.keys() == q.panels.keys() and all(
        [e.kind for e in p.panels[n].edges] == [e.kind for e in q.panels[n].edges] for n in p.panels)


def case(a,gid,owner):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    bp = folder/(sid+"_body_measurements.yaml")
    sp = folder/(sid+"_specification.json")
    dp = folder/(sid+"_design_params.yaml")
    source = read(sp)
    released = load_garmentcode(source)
    if a.paired_redraft:
        source = native_spec(gid,folder,None)
    native = load_garmentcode(source)
    if owner:
        plain = load_garmentcode(read(owner/"references"/sid/"plain"/sp.name))
    else:
        plain, _ = native_draft({"id":gid,"inputs":[digest(dp),digest(bp)]}, a.dataset, 1.)
    result = {"id":gid, "release":digest(sp), "compatible":compatible(native,plain), "rows":{}}
    if a.paired_redraft:
        result["released_difference_mm"] = (float(np.linalg.norm(samples(native)-samples(released),axis=1).max())
                                            if compatible(native,released) else None)
    if not result["compatible"]:
        return result
    caps = list(cap_edges(canonical(native)).values())
    arm = 10*yaml.safe_load(bp.read_text())["body"]["arm_length"]
    observed = {"clean":native}
    observed.update({("mid","upper")[t]:q for t,q in family(native,caps,1.2,(0,1)).items()})
    target = samples(plain)
    sleeve = np.array([n in {s[0] for s,_ in caps} for n in sorted(plain.panels)
                       for e in plain.panels[n].edges for _ in range(4)])
    for hist,raw in observed.items():
        row = result["rows"][hist] = {}
        try:
            incoming = native_edges(source,raw)[0] if hist!="clean" else source
        except NonrepresentableBezier as exc:
            row["failure"] = str(exc)
            continue
        specs = {}
        sources = {"direct": incoming}
        try:
            specs["direct"] = cad_outputs(incoming,arm,False,1.,"native")[0]
        except NonrepresentableBezier as exc:
            row["direct_failure"] = str(exc)
        try:
            cuts, _, methods = propose(load_garmentcode(incoming),True,True)
            restored = native_edges(incoming,cuts[methods["cubic_guides"]])[0]
            sources["staged"] = restored
            specs["staged"] = cad_outputs(restored,arm,False,1.,"native")[0]
        except NonrepresentableBezier as exc:
            row["staged_failure"] = str(exc)
        choices = {}
        for k,spec in specs.items():
            cut = load_garmentcode(spec)
            if a.length_interval:
                cut, bounds = fit_length_interval(load_garmentcode(sources[k]), cut, caps, arm)
                row.setdefault("length_interval_mm", {})[k] = bounds
                if bounds:
                    spec = native_edges(spec,cut)[0]
                    cut = load_garmentcode(spec)
            if a.whole_opening:
                cut,parts = whole_openings(load_garmentcode(sources[k]),cut,caps,arm,keep_floor=a.whole_opening=="floor",
                                           primary_only=a.whole_opening=="primary-placement")
                row.setdefault("whole_opening",{})[k] = parts
                if parts:
                    spec = native_edges(spec,cut)[0]
                    cut = load_garmentcode(spec)
            delta = np.linalg.norm(samples(cut)-target,axis=1)
            err = measure(spec,plain,1.)
            choices[k] = dict(err, upper_bound_pass=bool(err["cap_and_joins"] and delta.max()<=3),
                              max_mm=float(delta.max()),sleeve_max_mm=float(delta[sleeve].max()),
                              sleeve_mean_mm=float(delta[sleeve].mean()),other_max_mm=float(delta[~sleeve].max()),
                              **costs(cut,caps))
        row["choices"] = choices
        if choices:
            row["guide_seam"] = min(choices,key=lambda k:(round(choices[k]["guides"],8),round(choices[k]["seams"],8)))
            row["seam_guide"] = min(choices,key=lambda k:(round(choices[k]["seams"],8),round(choices[k]["guides"],8)))
            if a.source_order:
                prior = {k:load_garmentcode(sources[k]) for k in choices}
                row["source_order"], row["preserve_admissible"], row["source_scores"] = choose_equalization_order(prior,caps,arm)
                fractions = {k:segment_fraction_error(cut,caps) for k,cut in prior.items()}
                ranked = row["source_order"]
                row["segment_order"] = (min(fractions,key=lambda k:(round(fractions[k],8),k!=ranked))
                                        if all(v is not None for v in fractions.values()) else ranked)
                row["fraction_errors"] = fractions
    return result


def run(a):
    train = read(a.confirmation/"protocol.json")
    ids = [train["excluded_development"],*train["ids"]]
    hold = read(a.registration)["cases"]
    if set(ids) & set(hold):
        raise ValueError("Overlapping development and independent designs")
    owners = {g:d for d in a.study for g in read(d/"references/registration.json")["cases"]}
    a.out.mkdir(parents=True,exist_ok=True)
    record_json(a.out/"protocol.json", {"source":digest(Path(__file__)), "development":ids, "independent":hold,
                "length_interval":digest(Path(__file__).with_name("fit_sleeve_length_interval.py")) if a.length_interval else None,
                "source_order":a.source_order,
                "whole_opening":a.whole_opening,
                "opening_source":digest(Path(__file__).with_name("fit_whole_sleeve_opening.py")) if a.whole_opening else None,
                "incoming":"same-seed authored-factor redraft" if a.paired_redraft else "original release",
                "registration":digest(a.registration), "primary":"both affected cuts pass native cap and guard checks and all sampled boundaries are within 3mm of the independently redrafted plain garment",
                "controls":"clean gather without added damage; direct only, staged only, two flat selectors and per-input best candidate"})
    for block,group in (("development",ids),("independent",hold)):
        b=a.out/block
        b.mkdir(exist_ok=True)
        totals={}
        for gid in group:
            f=b/(gid.split("__")[-1]+".json")
            if not f.exists():
                record_json(f,case(a,gid,owners[gid] if block=="development" else None))
            r=read(f)
            if r["id"]!=gid:
                raise ValueError("Different stored donor")
            methods = ["direct","staged","guide_seam","seam_guide","best"]
            if a.source_order:
                methods.extend(("source_order","preserve_admissible","segment_order"))
            for method in methods:
                v=totals.setdefault(method,dict.fromkeys(("clean","mid","upper","both_faults","all"),0))
                passed={}
                for hist in ("clean","mid","upper"):
                    row=r["rows"].get(hist,{})
                    score=row.get("choices",{})
                    if not score:
                        passed[hist]=False
                    elif method=="best":
                        passed[hist]=any(x["upper_bound_pass"] for x in score.values())
                    else:
                        passed[hist]=score.get(row.get(method,method),{}).get("upper_bound_pass",False)
                    v[hist]+=passed[hist]
                v["both_faults"]+=passed["mid"] and passed["upper"]
                v["all"]+=all(passed.values())
        record_json(b/"summary.json",{"n":len(group),"methods":totals})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("confirmation","registration","dataset","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--study",type=Path,action="append",required=True)
    p.add_argument("--paired-redraft",action="store_true")
    p.add_argument("--length-interval",action="store_true",help="Use the bounded sleeve-length construction on compatible uncuffed panels.")
    p.add_argument("--source-order",action="store_true",help="Choose the edit order that yields the most consistent intermediate gathered cut.")
    p.add_argument("--whole-opening",choices=("midpoint","floor","primary-placement"),help="Redraft the connected cap or apply only its placement to the original primary curve.")
    run(p.parse_args())
