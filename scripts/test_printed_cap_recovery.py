"""Replay frozen sleeve repair choices from the printed geometry the deployed editor actually reads."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import decode, read
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import max_difference
from probe_program_cap_ambiguity import canonical
from select_native_cap_anchor import family
from sewable.core.pattern import load_garmentcode
from test_cap_placement_recovery import propose
from transfer_sleeve_witnesses import cap_edges


def grade(q, source, native, guards):
    try:
        spec, _ = native_edges(source, q)
    except NonrepresentableBezier:
        return {"export": False, "pass": False}
    cut = load_garmentcode(spec)
    error = max_difference(cut, native)
    lost = sum(abs(cut.edge(s).length() - cut.edge(t).length()) > 3 for s,t in guards)
    return {"export": True, "max_mm": error, "lost": lost, "pass": error <= 3 and lost == 0}


def case(a, gid, metadata):
    sid = gid.split("__")[-1]
    f = a.dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    if digest(f) != metadata["spec_hash"]:
        raise ValueError("Registered native spec changed")
    original = read(f)
    native = load_garmentcode(original)
    caps = list(cap_edges(canonical(native)).values())
    keys = {frozenset(e) for e in caps}
    guards = [(s.a,s.b) for s in native.stitches if frozenset((s.a,s.b)) not in keys and
              abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    clean = grade(decode(native)[0], original, native, guards)
    archived = read(a.control / (sid + ".json"))
    if archived["id"] != gid:
        raise ValueError("Different native control")
    rows = {}
    for t,observed in family(native, caps, 1.2, (0,1)).items():
        printed, _ = decode(observed)
        cuts, _, methods = propose(printed, distal_branch=True, cubic_guides=True)
        old = archived["rows"][str(t)]
        scores = {i: grade(q, original, native, guards) for i,q in cuts.items()}
        rows[t] = {"input_rounding_mm": max_difference(printed, observed), "choices": methods,
                   "scores": scores, "original": {k:old["candidates"][str(i)]["native_pass"]
                                                  for k,i in old["choices"].items()}}
    return {"id":gid, "clean_round_trip":clean, "rows":rows}


def run(a):
    reg = read(a.registration)
    control = read(a.control / "protocol.json")
    if control["registration"] != digest(a.registration) or not control["cubic_guides"]:
        raise ValueError("Different control cohort or method")
    if control["test"] != digest(Path(__file__).with_name("test_cap_placement_recovery.py")):
        raise ValueError("Placement method changed since the native control")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "control":digest(a.control / "summary.json"),
                "registration":digest(a.registration), "input":"unlabelled encode/decode after fault",
                "reference":"unrounded native boundary and all originally matched noncap joins",
                "primary":"native export with <=3mm maximum sampled boundary error and zero lost joins on both histories",
                "clean_control":"same export on printed, undamaged release"})
    totals, clean_pass = {}, 0
    for gid in reg["cases"]:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, case(a, gid, reg["native"][gid]))
        rec = read(f)
        if rec["id"] != gid:
            raise ValueError("Different saved donor")
        clean = rec["clean_round_trip"]["pass"]
        clean_pass += clean
        rows = list(rec["rows"].values())
        for k in rows[0]["choices"]:
            pair = [r["scores"][str(r["choices"][k])] for r in rows]
            was = all(r["original"][k] for r in rows)
            now = all(q["pass"] for q in pair)
            v = totals.setdefault(k, dict.fromkeys(("native","printed","gain","loss","printed_when_clean_passes"),0))
            for key,hit in (("native",was),("printed",now),("gain",now and not was),
                            ("loss",was and not now),("printed_when_clean_passes",clean and now)):
                v[key] += hit
    record_json(a.out / "summary.json", {"n":len(reg["cases"]), "clean_round_trip":clean_pass, "methods":totals})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","registration","control","out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
