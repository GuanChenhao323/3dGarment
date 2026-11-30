"""Interpret a diagnostic-form measurement with independent executable candidate drapes."""

import argparse
from pathlib import Path
from types import SimpleNamespace

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from replay_skirt_candidate_drapes import descriptor
from resolve_sleeve_from_drape import save
from run_paired_drape import compute
from test_selective_skirt_measurement import choose_lower


def clean(d):
    return bool(d.get("static") and d["body_collisions"] == 0 and d["self_collisions"] == 0)


def run(a):
    form = a.form_study / f"form_{a.percent}"
    collider = form / "form.json"
    observations = read(a.form_study / "summary.json")["rows"]
    targets = read(a.targets / "protocol.json")
    if read(a.form_study/"protocol.json")["targets"] != digest(a.targets/"protocol.json"):
        raise ValueError("Wrong form-study targets")
    if read(a.library/"protocol.json")["study"] != digest(a.targets/"protocol.json"):
        raise ValueError("Input paths point to different target sets")
    save(a.out/"protocol.json", {"source":digest(Path(__file__)),"targets":digest(a.targets/"protocol.json"),
         "library":digest(a.library/"protocol.json"),"form_study":digest(a.form_study/"summary.json"),
         "form":digest(collider),"percent":a.percent,"reference":"closest independently draped candidate; one target reading rounded to ten mm"})
    rows = []
    for gid in targets["ids"]:
        sid = gid.split("__")[-1]
        folder = a.library / sid
        trace = read(a.targets/sid/"trace.json")
        eligible = {(r["truth"],str(r["repeat"])):r["supplied_joint"] for r in trace["observations"]}
        setup = SimpleNamespace(config=folder/"candidate_material.yaml", texture=a.texture, system_dir=a.system_dir,
                                body_collider=collider, body_measurements=form/"measures.yaml", idle_card=True)
        lengths, quality = {}, {}
        for arm in ("keep","undo"):
            path = folder/arm/(sid+"_specification.json")
            original = read(folder/arm/"result.json")["stamp"]
            if (digest(path),digest(setup.config),digest(a.texture)) != tuple(original[k] for k in ("cut","material","texture")):
                raise ValueError("Candidate cut, material or texture changed")
            dest = a.out/sid/arm
            report = dest/"result.json"
            if not report.exists():
                save(report,compute(path,None,dest/"simulation",setup))
            saved = read(report)
            desc = descriptor(saved)
            if "drape" in saved and saved["drape"]["body_collider_sha256"] != read(collider)["ply_sha256"]:
                raise ValueError("Candidate did not use the observed form")
            lengths[arm] = desc["length_mm"] if desc else None
            quality[arm] = clean(saved.get("drape",{}))
        for obs in observations:
            if obs["id"] != gid or obs["percent"] != a.percent:
                continue
            truth = obs["truth"]
            measured = obs["hem_mm"]
            decisions = {}
            for bias in (-10,0,10):
                tape = 10*round(measured/10)+bias if measured is not None else None
                decisions[str(bias)] = choose_lower({k:abs(v-tape) for k,v in lengths.items()}) if tape is not None and None not in lengths.values() else None
            joint = decisions["0"]==truth and eligible[truth,str(obs["repeat"])]
            valid = obs["clean"] and all(quality.values())
            rows.append({"id":gid,"truth":truth,"repeat":obs["repeat"],"refs_mm":lengths,"clean_refs":quality,
                         "observed_mm":measured,"choices":decisions,"joint":joint,"strict":valid and joint,
                         "strict_bias10":valid and joint and all(choice==truth for choice in decisions.values())})
    if len(rows) != 4*len(targets["ids"]):
        raise ValueError("Incomplete diagnostic-form observations")
    save(a.out/"summary.json",{"rows":rows,"counts":{k:sum(r[k] for r in rows) for k in ("joint","strict","strict_bias10")}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("targets","library","form-study","texture","system-dir","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--percent",type=int,default=90)
    run(p.parse_args())
