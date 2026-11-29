"""Choose a cap anchor from seam compatibility and sleeve landmarks on the observed cut."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from anchor_cap_repairs import anchored
from edit_matched_cap_intents import decode, read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_program_cap_ambiguity import canonical
from repair_cap_placement_pairs import shrink_cap
from score_repair_geometry import samples
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def family(cut, caps, multiplier, fractions):
    lengths = {s: multiplier * cut.edge(s).length() for s, _ in caps}
    mid = shrink_cap(cut, caps, target_lengths=lengths, deadband_mm=0)
    upper = anchored(cut, caps, True, True, span=(None, False), target_lengths=lengths, deadband_mm=0)
    result = {}
    for t in fractions:
        if t in (0, 1):
            result[t] = upper if t else mid
            continue
        q = mid.copy()
        for (n, idx), _ in caps:
            p = q.panels[n]
            delta = upper.edge((n, idx)).start - mid.edge((n, idx)).start
            if not np.allclose(upper.edge((n, idx)).pts, np.asarray(mid.edge((n, idx)).pts) + delta,
                               atol=1e-7, rtol=0):
                raise ValueError("Anchors do not preserve the same cap shape")
            p.vertices[list(p.endpoints[idx])] += t * delta
            for ctrl in p.edges[idx].pts[1:-1]:
                ctrl += t * delta
            p.sync_edges()
        result[t] = q
    return result


def costs(q, caps):
    moving = {}
    guide_errors = []
    for (n, idx), _ in caps:
        p = q.panels[n]
        ends = set(p.endpoints[idx])
        moving[n] = ends
        edges = [e for e, vertices in zip(p.edges, p.endpoints)
                 if e.kind == "line" and ends.isdisjoint(vertices) and e.length() > 1e-6]
        if not edges:
            continue
        edge = max(edges, key=lambda e: e.length())
        d = (edge.end - edge.start) / edge.length()
        axes = np.array([d, [-d[1], d[0]]])
        rest = np.delete(p.vertices, list(ends), axis=0)
        for i in ends:
            guide_errors.extend(np.min(np.abs((rest - p.vertices[i]) @ axes.T), axis=0))
    cap_keys = {frozenset(k) for k in caps}
    residuals = []
    for stitch in q.stitches:
        pair = stitch.a, stitch.b
        if frozenset(pair) in cap_keys:
            continue
        if any(n in moving and not moving[n].isdisjoint(q.panels[n].endpoints[i]) for n, i in pair):
            residuals.append(abs(q.edge(stitch.a).length() - q.edge(stitch.b).length()))
    return {k: float(np.minimum(values, 3).mean()) if values else 0.0
            for k, values in (("guides", guide_errors), ("seams", residuals))}


def trial(a, gid):
    sid = gid.split("__")[-1]
    src = a.dataset.joinpath(*gid.split("__"), sid + "_specification.json")
    native = load_garmentcode(read(src))
    caps = list(cap_edges(canonical(native)).values())
    if len(caps) != 4:
        raise ValueError("Different sleeve interface")
    keys = {frozenset(pair) for pair in caps}
    guards = [(s.a, s.b) for s in native.stitches if frozenset((s.a, s.b)) not in keys
              and abs(native.edge(s.a).length() - native.edge(s.b).length()) <= 3]
    ref = samples(native)
    rows = {}
    for forward, fault in family(native, caps, 1.2, (0, .5, 1)).items():
        stationary = np.linalg.norm(samples(fault) - ref, axis=1) <= 1e-6
        for form, obs in (("native", fault), ("printed", decode(fault)[0])):
            opts = family(obs, caps, 1 / 1.2, (0, .25, .5, .75, 1))
            metrics = {t: costs(q, caps) for t, q in opts.items()}
            methods = {"upper": 1, "midpoint": 0}
            for rule in ("guides", "seams", "joint", "joint_endpoints"):
                allowed = (0, 1) if rule == "joint_endpoints" else tuple(opts)
                def rank(t):
                    c = metrics[t]
                    loss = sum(c.values()) if rule.startswith("joint") else c[rule]
                    return round(loss, 8), -t
                methods[rule] = min(allowed, key=rank)
            truth = {}
            initial = samples(obs)
            for t, q in opts.items():
                xyz = samples(q)
                err = np.linalg.norm(xyz - ref, axis=1)
                length = max(abs(q.edge(s).length() - native.edge(s).length()) for s, _ in caps)
                lost = sum(abs(q.edge(s).length() - q.edge(v).length()) > 3 for s, v in guards)
                moved = int(np.sum(np.linalg.norm(xyz - initial, axis=1)[stationary] > 1))
                truth[str(t)] = {"mae_mm": float(err.mean()), "max_mm": float(err.max()),
                                 "cap_error_mm": float(length), "lost": lost, "moved": moved,
                                 "cad": bool(length <= 3 and not lost and not moved)}
            rows[f"{form}/{forward}"] = {"selection": methods, "costs": metrics, "truth": truth}
    return {"id": gid, "source": digest(src), "rows": rows}


def run(a):
    ids = sorted(read(a.registration)["cases"], key=lambda g: hashlib.sha256(g.encode()).digest())
    if ids[:4] != read(a.first / "protocol.json")["ids"]:
        raise ValueError("Exploratory donors differ")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(a.out / "protocol.json", {"source": digest(Path(__file__)), "roster": digest(a.registration),
                "exploratory": ids[:4], "heldout": ids[4:], "forward": [0, .5, 1],
                "inverse": [0, .25, .5, .75, 1], "threshold_mm": 3, "tie": "upper"})
    summary = {}
    for idx, gid in enumerate(ids):
        f = a.out / (gid.split("__")[-1] + ".json")
        if not f.exists():
            record_json(f, trial(a, gid))
        rec = read(f)
        if rec["id"] != gid:
            raise ValueError("Different saved garment")
        for case, row in rec["rows"].items():
            for method, t in row["selection"].items():
                tag = "/".join(("first4" if idx < 4 else "heldout8", case.split("/")[0], method))
                v = summary.setdefault(tag, {"cases": 0, "cad": 0, "anchor": 0, "mae_mm_sum": 0.0})
                target = row["truth"][str(t)]
                v["cases"] += 1
                v["cad"] += target["cad"]
                v["anchor"] += t == float(case.split("/")[1])
                v["mae_mm_sum"] += target["mae_mm"]
    record_json(a.out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "registration", "first", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
