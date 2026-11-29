"""Evaluate observable repair choices on every eligible sleeve, including uncertified alternatives."""

import argparse
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import infer_preimages, max_difference, replay_difference
from probe_program_cap_ambiguity import canonical
from select_native_cap_anchor import costs, family
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def propose(observed):
    caps = list(cap_edges(canonical(observed)).values())
    cuts = infer_preimages(observed, caps)
    info = {}
    for i, q in cuts.items():
        replay = family(q, caps, 1.2, [i])[i]
        info[i] = dict(costs(q, caps), replay_mm=replay_difference(observed, replay))
    def choose(keys):
        def rank(i):
            v = info[i]
            values = {"invalid_replay": v["replay_mm"] >= 1e-6,
                      "guides": round(v["guides"], 8), "seams": round(v["seams"], 8)}
            return tuple(values[k] for k in keys) + (-i,)
        return min(cuts, key=rank)

    methods = {"mid": 0, "upper": 1, "guides": choose(["guides"]), "seams": choose(["seams"]),
               "guide_seam": choose(["guides", "seams"]), "replay_only": choose(["invalid_replay"]),
               "replay_guide_seam": choose(["invalid_replay", "guides", "seams"])}
    return cuts, info, methods


def case(dataset, gid, metadata):
    sid = gid.split("__")[-1]
    f = dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    if digest(f) != metadata["spec_hash"]:
        raise ValueError("Registered native source changed")
    native = load_garmentcode(read(f))
    caps = list(cap_edges(canonical(native)).values())
    keys = {frozenset(pair) for pair in caps}
    guards = [(s.a,s.b) for s in native.stitches if frozenset((s.a,s.b)) not in keys and
              abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    rows = {}
    for t, observed in family(native, caps, 1.2, (0, 1)).items():
        cuts, info, methods = propose(observed)
        for i, q in cuts.items():
            err = max_difference(q, native)
            lost = sum(abs(q.edge(s).length() - q.edge(v).length()) > 3 for s,v in guards)
            info[i].update(error_mm=err, lost=lost, boundary=err <= 3, retained=lost == 0)
        rows[t] = {"candidates": info, "choices": methods}
    return {"id": gid, "rows": rows}


def run(a):
    reg = read(a.registration)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"registration": digest(a.registration), "test": digest(Path(__file__)),
                "inversion": digest(Path(__file__).with_name("probe_cap_anchor_ambiguity.py")),
                "primary": "maximum sampled boundary error <= 3 mm on both histories, all eligible designs",
                "secondary": "zero lost native matched noncap joins on both histories"})
    totals = {}
    for gid in reg["cases"]:
        path = a.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            record_json(path, case(a.dataset, gid, reg["native"][gid]))
        saved = read(path)
        if saved["id"] != gid:
            raise ValueError("Different stored donor")
        rows = list(saved["rows"].values())
        for method in rows[0]["choices"]:
            pair = [r["candidates"][str(r["choices"][method])] for r in rows]
            n = totals.setdefault(method, {"both_boundary": 0, "both_retained": 0, "both_joint": 0,
                                           "individual_boundary": 0})
            n["both_boundary"] += all(c["boundary"] for c in pair)
            n["both_retained"] += all(c["retained"] for c in pair)
            n["both_joint"] += all(c["retained"] and c["boundary"] for c in pair)
            n["individual_boundary"] += sum(c["boundary"] for c in pair)
    record_json(a.out / "summary.json", {"n": len(reg["cases"]), "methods": totals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "dataset", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    run(parser.parse_args())
