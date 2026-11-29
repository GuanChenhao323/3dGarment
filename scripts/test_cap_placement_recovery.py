"""Evaluate observable repair choices on every eligible sleeve, including uncertified alternatives."""

import argparse
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import NonrepresentableBezier, native_edges
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_cap_anchor_ambiguity import infer_preimages, max_difference, replay_difference
from probe_program_cap_ambiguity import canonical
from select_native_cap_anchor import costs, family
from sewable.core.geometry import polygon_self_intersections
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def distal_preimage(observed, caps, upper):
    """Restore the fixed outer cap endpoint when a cap straddles its distal seam after damage."""
    result = upper.copy()
    joined = {ref for s in observed.stitches for ref in (s.a, s.b)}
    moved = 0
    for (name, idx), _ in caps:
        incoming = observed.panels[name]
        panel = result.panels[name]
        ends = list(panel.endpoints[idx])
        x = incoming.vertices[ends, 0]
        options = [(min(abs(x - e.start[0])), j, e.start[0]) for j,e in enumerate(incoming.edges)
                   if (name, j) in joined and set(ends).isdisjoint(incoming.endpoints[j])
                   and abs(e.start[0] - e.end[0]) <= 1e-6]
        if not options:
            continue
        _, _, distal = max(options)
        before = panel.vertices[ends, 0].copy()
        if np.prod(before - distal) > 0:
            continue
        far = int(np.argmax(abs(x - distal)))
        shift = x[far] - before[far]
        if np.prod(before + shift - distal) <= 0:
            continue
        panel.vertices[ends, 0] += shift
        for point in panel.edges[idx].pts[1:-1]:
            point[0] += shift
        panel.sync_edges()
        moved += 1
    return result if moved else None


def cubic_guide_candidate(observed, caps, base):
    """Extrapolate an incident cubic from its two retained controls and its stationary endpoint."""
    result = base.copy()
    changed = 0
    for (name, idx), _ in caps:
        p = observed.panels[name]
        ends = list(p.endpoints[idx])
        repaired = result.panels[name]
        shifts = []
        for j,e in enumerate(p.edges):
            if j == idx or e.kind != "cubic":
                continue
            a,b = p.endpoints[j]
            if (a in ends) == (b in ends):
                continue
            c1,c2 = e.pts[1:-1]
            step = c2 - c1
            length = np.linalg.norm(step)
            if length < 1e-6:
                continue
            if b in ends:
                mismatch, pos, moving = c1 - p.vertices[a] - step, p.vertices[a] + 3*step, b
            else:
                mismatch, pos, moving = p.vertices[b] - c2 - step, p.vertices[b] - 3*step, a
            if np.linalg.norm(mismatch) <= max(.15, .05 * length):
                shifts.append(pos - repaired.vertices[moving])
        if not shifts or np.ptp(shifts,axis=0).max() > .5:
            continue
        offset = np.mean(shifts,axis=0)
        offset[np.abs(offset) <= .25] = 0
        if not np.any(offset):
            continue
        repaired.vertices[ends] += offset
        for c in repaired.edges[idx].pts[1:-1]:
            c += offset
        repaired.sync_edges()
        if not repaired.is_loop() or repaired.area() <= 0 or polygon_self_intersections(repaired.outline(.1)):
            return None
        changed += 1
    return result if changed else None


def propose(observed, distal_branch=False, cubic_guides=False):
    caps = list(cap_edges(canonical(observed)).values())
    cuts = infer_preimages(observed, caps)
    if distal_branch:
        alternate = distal_preimage(observed, caps, cuts[1])
        if alternate is not None:
            replay = family(alternate, caps, 1.2, [1])[1]
            if replay_difference(observed, replay) < 1e-6 and canonical(replay) == canonical(observed):
                cuts[2] = alternate
    info = {}
    for i, q in cuts.items():
        fault = min(i, 1)
        replay = family(q, caps, 1.2, [fault])[fault]
        info[i] = dict(costs(q, caps), replay_mm=replay_difference(observed, replay))
    def choose(keys, include_distal=False):
        def rank(i):
            v = info[i]
            values = {"invalid_replay": v["replay_mm"] >= 1e-6,
                      "guides": round(v["guides"], 8), "seams": round(v["seams"], 8)}
            return tuple(values[k] for k in keys) + ((1, 0, 2)[i],)
        return min(cuts if include_distal else (0, 1), key=rank)

    methods = {"mid": 0, "upper": 1, "guides": choose(["guides"]), "seams": choose(["seams"]),
               "guide_seam": choose(["guides", "seams"]), "replay_only": choose(["invalid_replay"]),
               "replay_guide_seam": choose(["invalid_replay", "guides", "seams"])}
    if distal_branch:
        methods["distal_guide_seam"] = choose(["guides", "seams"], include_distal=True)
    if cubic_guides:
        base = methods["distal_guide_seam"]
        methods["cubic_guides"] = base
        candidate = cubic_guide_candidate(observed, caps, cuts[base])
        if candidate is not None:
            fault = min(base,1)
            replay = family(candidate, caps, 1.2, [fault])[fault]
            err = replay_difference(observed,replay)
            if err <= 3:
                cuts[3] = candidate
                info[3] = dict(costs(candidate,caps), replay_mm=err)
                methods["cubic_guides"] = 3
    return cuts, info, methods


def case(dataset, gid, metadata, distal_branch=False, cubic_guides=False):
    sid = gid.split("__")[-1]
    f = dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    if digest(f) != metadata["spec_hash"]:
        raise ValueError("Registered native source changed")
    source = read(f)
    native = load_garmentcode(source)
    caps = list(cap_edges(canonical(native)).values())
    keys = {frozenset(pair) for pair in caps}
    guards = [(s.a,s.b) for s in native.stitches if frozenset((s.a,s.b)) not in keys and
              abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    rows = {}
    for t, observed in family(native, caps, 1.2, (0, 1)).items():
        cuts, info, methods = propose(observed, distal_branch, cubic_guides)
        for i, q in cuts.items():
            err = max_difference(q, native)
            lost = sum(abs(q.edge(s).length() - q.edge(v).length()) > 3 for s,v in guards)
            info[i].update(error_mm=err, lost=lost, boundary=err <= 3, retained=lost == 0)
            if cubic_guides:
                try:
                    encoded, _ = native_edges(source, q)
                except NonrepresentableBezier:
                    info[i]["native_pass"] = False
                    info[i]["native_export"] = False
                else:
                    actual = load_garmentcode(encoded)
                    discrepancy = max_difference(actual, q)
                    if discrepancy > 1e-5:
                        raise ValueError("Encoded candidate differs from the evaluated boundary")
                    info[i]["native_pass"] = max_difference(actual, native) <= 3 and lost == 0
                    info[i]["native_export"] = True
        rows[t] = {"candidates": info, "choices": methods}
    return {"id": gid, "rows": rows}


def run(a):
    reg = read(a.registration)
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"registration": digest(a.registration), "test": digest(Path(__file__)),
                "inversion": digest(Path(__file__).with_name("probe_cap_anchor_ambiguity.py")),
                "distal_branch": a.distal_branch, "cubic_guides": a.cubic_guides,
                "primary": "maximum sampled boundary error <= 3 mm on both histories, all eligible designs",
                "secondary": "zero lost native matched noncap joins on both histories"})
    totals = {}
    for gid in reg["cases"]:
        path = a.out / (gid.split("__")[-1] + ".json")
        if not path.exists():
            record_json(path, case(a.dataset, gid, reg["native"][gid], a.distal_branch, a.cubic_guides))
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
            if a.cubic_guides:
                n["both_native"] = n.get("both_native", 0) + all(c["native_pass"] for c in pair)
                n["both_exportable"] = n.get("both_exportable", 0) + all(c["native_export"] for c in pair)
    record_json(a.out / "summary.json", {"n": len(reg["cases"]), "methods": totals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "dataset", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--distal-branch", action="store_true")
    parser.add_argument("--cubic-guides", action="store_true")
    args = parser.parse_args()
    if args.cubic_guides and not args.distal_branch:
        parser.error("--cubic-guides compares against --distal-branch")
    run(args)
