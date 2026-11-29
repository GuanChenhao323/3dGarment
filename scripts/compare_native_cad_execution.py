"""Hold the observed drape decision fixed and execute both CAD precisions on the same incoming pattern."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import max_difference
from probe_cap_placement_evidence import native_draft, program_twins
from probe_program_cap_ambiguity import canonical
from replay_sleeve_resolution import grade
from resolve_sleeve_from_drape import cad_outputs
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def output_hash(spec):
    return hashlib.sha256(json.dumps(spec, indent=2, allow_nan=False).encode()).hexdigest()


def case(a, gid):
    sid = gid.split("__")[-1]
    f = a.study / "references" / sid / "gather" / (sid+"_specification.json")
    src = read(f)
    actual = load_garmentcode(src)
    printed = decode(actual)[0]
    results = read(a.study / "explicit_resolution" / (sid+".json"))
    params = read(a.cohort / (sid+".json"))
    if params["id"] != gid or results["id"] != gid:
        raise ValueError("Different study donor")
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = 10*yaml.safe_load((folder/(sid+"_body_measurements.yaml")).read_text())["body"]["arm_length"]
    plain, pg, gather, gg, damaged = program_twins(params, a.dataset)
    mismatch = max_difference(actual, gather)
    if mismatch > 1e-5 or max_difference(printed, decode(damaged)[0]) > 1e-5:
        raise ValueError(f"Incoming source differs from the registered design by {mismatch} mm")
    targets = {("gather","repair"):(gather,gg), ("plain","repair"):(plain,pg),
               ("gather","edit"):native_draft(params,a.dataset,1.32),
               ("plain","edit"):native_draft(params,a.dataset,1.1)}
    caps = list(cap_edges(canonical(actual)).values())
    rows = {}
    queries = results["queries"]
    for precision in ("printed","native"):
        specs = {k: dict(zip(("repair","edit"), cad_outputs(src,arm,k=="keep",1.1,precision)))
                 for k in ("keep","repair")}
        if precision == "printed":
            for q in queries.values():
                if any(output_hash(v) != q[k+"_sha256"] for k,v in specs[q["action"]].items()):
                    raise ValueError("Printed CAD no longer reproduces the archived file")
        elif specs["keep"]["repair"] != src:
            raise ValueError("Native keep changed the incoming cut")
        for history in ("gather","plain"):
            actions = {q["action"] for k,q in queries.items() if k.startswith(history)}
            if not actions or None in actions:
                raise ValueError("Missing registered action")
            for action in sorted(actions):
                for task, spec in specs[action].items():
                    cut = load_garmentcode(spec)
                    for target_precision,raw in (("printed",printed),("native",actual)):
                        ok,lost,bad,mean = grade(raw,cut,*targets[history,task],caps,task,history,
                                                 native_target=target_precision=="native")
                        ref = targets[history,task][0]
                        if target_precision == "printed":
                            ref = decode(ref)[0]
                        rows.setdefault(precision+"/"+target_precision,{})[history+"/"+action+"/"+task] = {
                            "pass":ok, "lost":lost, "stationary_moved":bad, "mean_mm":mean,
                            "max_mm":max_difference(cut,ref)}
    joint = {k:all(x["pass"] for x in v.values()) for k,v in rows.items()}
    if joint["printed/printed"] != results["cad_all"]:
        raise ValueError("Archived CAD outcome failed replay")
    return {"id":gid, "incoming":digest(f), "rows":rows, "joint":joint}


def run(a):
    reg = read(a.study / "explicit_resolution/protocol.json")
    a.out.mkdir(parents=True,exist_ok=True)
    record_json(a.out/"protocol.json", {"source":digest(Path(__file__)), "resolver":digest(Path(__file__).with_name("resolve_sleeve_from_drape.py")),
                "registered":digest(a.study/"explicit_resolution/protocol.json"), "ids":reg["ids"],
                "primary":"all observed repair and edit actions satisfy the unrounded native redraft checks",
                "control":"regenerate every printed output file hash and every registered donor outcome"})
    totals = {}
    for gid in reg["ids"]:
        f = a.out/(gid.split("__")[-1]+".json")
        if not f.exists():
            record_json(f,case(a,gid))
        r = read(f)
        if r["id"] != gid:
            raise ValueError("Different frozen donor")
        for k,hit in r["joint"].items():
            totals[k] = totals.get(k,0)+hit
    record_json(a.out/"summary.json", {"n":len(reg["ids"]), "joint":totals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("study","dataset","cohort","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    run(parser.parse_args())
