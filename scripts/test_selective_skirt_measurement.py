"""Request a rounded hem length when two silhouette cues disagree across fixed fabric endpoints."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from resolve_sleeve_from_drape import save


def choose_lower(costs):
    if costs["keep"]==costs["undo"]:
        return None
    return min(costs,key=costs.get)


def run(targets, soft, stiff, out):
    ids = read(targets/"protocol.json")["ids"]
    for source in (soft,stiff):
        reg = read(source/"protocol.json")
        if reg["ids"]!=ids or reg["yaw"]!=0:
            raise ValueError("Expected identical garments and frontal calibration")
    save(out/"protocol.json", {"ids":ids, "targets":digest(targets/"protocol.json"),
         "soft":digest(soft/"protocol.json"), "stiff":digest(stiff/"protocol.json"), "source":digest(Path(__file__)),
         "primary":"four agreeing votes from cloth mask and lower contour at bend 1 and 500; otherwise request hem rounded to 10mm",
         "reference":"closest flat hem; fallback-only observation taken from native drape; unresolved ties retain zero credit"})
    rows = []
    for gid in ids:
        sid = gid.split("__")[-1]
        trace = read(targets/sid/"trace.json")
        a,b = [read(folder/(sid+".json")) for folder in (soft,stiff)]
        if a["id"]!=gid or b["id"]!=gid:
            raise ValueError("Different garment")
        donor = []
        for first,second,t in zip(a["rows"],b["rows"],trace["observations"],strict=True):
            if any((r["truth"],int(r["repeat"])) != (t["truth"],t["repeat"]) for r in (first,second)):
                raise ValueError("Mismatched target observation")
            votes = [r["choices"][cue] for r in (first,second) for cue in ("garment_mask","lower_contour")]
            decision = votes[0] if len(set(votes))==1 else None
            margin = first["signed_margin"]["garment_mask"]+second["signed_margin"]["garment_mask"]
            baseline = "keep" if margin>0 else "undo" if margin<0 else None
            measured = (10*round(t["hem_mm"]/10)) if "hem_mm" in t else None
            by_length = choose_lower({k:abs(v-measured) for k,v in trace["candidate_hems_mm"].items()}) if measured is not None else None
            policies = {"image_only":baseline, "selective":decision or by_length, "always_measure":by_length,
                        "unanimous_only":decision}
            donor.append({"truth":t["truth"],"repeat":t["repeat"],"votes":votes,"request":decision is None,
                          "rounded_mm":measured, "choices":policies, "joint":{
                              k:v==t["truth"] and t["supplied_joint"] for k,v in policies.items()}})
        save(out/(sid+".json"),{"id":gid,"rows":donor})
        rows.extend(donor)
    n = len(rows)
    nquery = sum(r["request"] for r in rows)
    counts = {k:sum(r["joint"][k] for r in rows) for k in rows[0]["joint"]}
    # Expectation if exactly this many observation slots were chosen uniformly.
    expected = counts["image_only"]+(nquery/n)*(counts["always_measure"]-counts["image_only"])
    save(out/"summary.json",{"observations":n,"designs":len(ids),"requested":nquery,"joint":counts,
         "random_request_expected_joint":expected,
         "unanimous_action_errors":sum(not r["request"] and r["choices"]["unanimous_only"]!=r["truth"] for r in rows)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("targets","soft","stiff","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    run(a.targets,a.soft,a.stiff,a.out)
