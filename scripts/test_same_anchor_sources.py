"""Certify distinct native sources that agree even on the forward fault operator."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import infer_preimages, max_difference, replay_difference
from probe_program_cap_ambiguity import canonical
from select_native_cap_anchor import family
from sewable.core.geometry import polygon_self_intersections
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def case(gid, data, out, expected_hash):
    sid = gid.split("__")[-1]
    spec = data.joinpath(*gid.split("__"), sid + "_specification.json")
    if digest(spec) != expected_hash:
        raise ValueError("Registered release changed")
    source = read(spec)
    native = load_garmentcode(source)
    caps = list(cap_edges(canonical(native)).values())
    cap_keys = {frozenset(c) for c in caps}
    guards = [(s.a, s.b) for s in native.stitches if frozenset((s.a, s.b)) not in cap_keys and
              abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    result = {}
    for t, observation in family(native, caps, 1.2, (0, 1)).items():
        inferred = infer_preimages(observation, caps)[t]
        try:
            encoded = native_edges(source, inferred)[0]
        except NonrepresentableBezier as e:
            result[str(t)] = {"witness": False, "native_export_failure": str(e)}
            continue
        alt = load_garmentcode(encoded)
        replay = family(alt, caps, 1.2, [t])[t]
        err = replay_difference(observation, replay)
        same = canonical(observation) == canonical(replay)
        gap = max_difference(native, alt)
        lost = sum(abs(alt.edge(s).length() - alt.edge(v).length()) > 3 for s,v in guards)
        cap_err = max(abs(alt.edge(s).length() - native.edge(s).length()) for s,_ in caps)
        simple = all(p.panels[s[0]].is_loop() and p.panels[s[0]].area() > 0 and
                     not polygon_self_intersections(p.panels[s[0]].outline(.1))
                     for s,_ in caps for p in (native, alt))
        if encoded["pattern"]["stitches"] != source["pattern"]["stitches"]:
            raise ValueError("Stitch order changed")
        valid = bool(same and err < 1e-6 and cap_err < 1e-6 and not lost and simple and gap > 2)
        result[str(t)] = dict(witness=valid, raw_replay_mm=err, printed_equal=same, cap_error_mm=cap_err,
                              separation_mm=gap, lower_bound_mm=gap / 2, matched_joins=len(guards),
                              matched_lost=lost, simple_sleeves=simple)
        if valid:
            dest = out / sid / str(t) / spec.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            record_json(dest, encoded)
    return {"id": gid, "source": expected_hash, "rows": result}


def run(a):
    reg = read(a.registration)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "registration": digest(a.registration),
                "factor": 1.2, "same_anchor": True, "max_replay_mm": 1e-6, "min_separation_mm": 2})
    witnesses = []
    for gid in reg["cases"]:
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, case(gid, a.dataset, a.out, reg["native"][gid]["spec_hash"]))
        x = read(f)
        if x["id"] != gid:
            raise ValueError("Different cached design")
        for t,r in x["rows"].items():
            if r["witness"]:
                witnesses.append({"id": gid, "anchor": t, **r})
    record_json(a.out / "summary.json", {"designs": len(reg["cases"]), "witnesses": witnesses})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "registration", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(parser.parse_args())
