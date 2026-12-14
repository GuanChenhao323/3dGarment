"""Fixed-world-control, directed feasibility diagnostics. Never supply truth to inference."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort, displacement, records
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import impossible
from shared_endpoint_bound import diagnose, lower, model, worst
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

NO = ("individual", "joint")
YES = ("initial", "witness", "archived")
STATES = (*NO, *YES, "unknown", "inherited", "incomplete", "rejected")


def classify(p, ops):
    bad = sorted(impossible(p, ops))
    if bad:
        return {"status": "individual", "indices": bad}
    r = json.loads(compact(diagnose(p, ops)))
    if r["status"] == "joint":
        bound = lower(model(p, ops), r["dual"])
        if bound <= 3.00001 or abs(bound - r["bound"]) > 1e-7:
            raise ValueError("Dual replay failed")
    if r["status"] == "witness":
        q = p.copy()
        for name, i, u in r["moves"]:
            q.panels[name].vertices[i] += np.array(u)
        for panel in q.panels.values():
            panel.sync_edges()
        if displacement(p, q) > 10.000001 or worst(q, ops) > 3:
            raise ValueError("Invalid seam witness")
    return r


def supplied(doc, case, margin):
    p, ops, error = parse_output(target_of(doc), "program")
    methods = case["proof"]["target"]["methods"]
    item = methods["original"]
    if error or item["ops"] != ops:
        raise ValueError("Stale program")
    result = margin["states"]["original"]
    points = (
        margin["proof"]["original"] if result["moved"] else methods[item["owner"]]
    )["vertices"]
    q = p.copy()
    for name, x in points.items():
        q.panels[name].vertices[:] = x
        q.panels[name].sync_edges()
    n = sum(int(residual(q, t) > 3) for t in ops)
    if n != result["after"]["over"] or displacement(p, q) > 10.000001:
        raise ValueError("Stale endpoint witness")
    data = classify(p, ops) if n else {"status": "archived"}
    return {"target": {"over": int(n > 0), "reference": data}}


def generated(d, g, readout):
    e = d["entry"]
    out = {}
    for stage, key in (("free", "fixed"), ("closed", "learned")):
        score = g["scores"][key]
        if e["status"] != "ok" or not score["complete"]:
            label = "rejected" if e["status"] != "ok" else "incomplete"
            out[stage] = {
                m: {"status": label} for m in ("reference", "predicted", "both")
            }
            continue
        owner = "free" if stage == "free" else e["owners"]["learned"]
        obj = e["drafts"][owner]["geometry"]
        p, _, err = parse_output(compact(obj), "geometry")
        truth = g["proof"][owner]["initial"]["ops"]
        request = readout["results"][stage]["proof"]["requests"]["original"]

        def edges(ops):
            return sorted(pair(*op[1:3]) for op in ops)

        if err or edges(truth) != edges(request) or len(request) != len(p.stitches):
            raise ValueError("Different seam addresses")
        a = classify(p, truth)
        b = classify(p, request)
        if a["status"] in NO or b["status"] in NO:
            c = {"status": "inherited"}
        else:
            c = classify(p, truth + request)
            if c["status"] == "individual":
                raise ValueError("Missed individual")
        out[stage] = {"reference": a, "predicted": b, "both": c}
    return out


def table(rows):
    summary = []
    for stage in ("target", "free", "closed"):
        seq = [r["data"][stage] for r in rows if stage in r["data"]]
        if not seq:
            continue
        for method in (
            ("reference",) if stage == "target" else ("reference", "predicted", "both")
        ):
            labels = [v[method]["status"] for v in seq]
            t = {k: labels.count(k) for k in STATES}
            if sum(t.values()) != len(seq):
                raise ValueError("Bad group")
            # Separate individual solvability witnesses make incompatibility conclusive.
            proven = (
                sum(
                    int(
                        v["reference"]["status"] in YES
                        and v["predicted"]["status"] in YES
                        and v["both"]["status"] == "joint"
                    )
                    for v in seq
                )
                if method == "both"
                else 0
            )
            summary.append(
                dict(
                    stage=stage,
                    method=method,
                    n=len(seq),
                    **t,
                    conflict_with_witnesses=proven,
                )
            )
    return {"scores.csv": summary}


def run(paired, refs, target, margin, draw, grade, readout, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    cases = cohort(paired, refs)
    docs = paired / "program.val.jsonl"
    roots = (target, margin, draw, grade, readout)
    meta = [read(r / "protocol.json") for r in roots]
    seals = [target / "all.json", *[r / "all/done.json" for r in roots[1:]]]
    hashes = [digest(s) for s in seals]
    sealed = [read(s) for s in seals]
    for i, (root, m, s) in enumerate(zip(roots, meta, sealed, strict=True)):
        if signature(m["helpers"]) != m["helpers"] or s[
            "source" if i else "protocol"
        ] != digest(root / "protocol.json"):
            raise ValueError("Changed inputs")
    if (
        len(cases) != 500
        or meta[0]["source"] != digest(docs)
        or meta[0]["refs"] != digest(refs)
        or meta[1]["target"] != hashes[0]
        or meta[2]["paired"] != digest(paired / "paired.json")
        or meta[3]["refs"] != digest(refs)
        or meta[3]["source"] != hashes[2]
        or meta[4]["sources"] != hashes[2:4]
    ):
        raise ValueError("Wrong cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "shared_endpoint_bound",
                    "shared_lengths",
                    "seam_reach",
                    "solve_local_seam_graph",
                    "score_coupled_images",
                    "score_stitch_program",
                    "repair_rectangular_panels",
                    "draw_port_stream",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    files = {}
    rows = []
    for i, (ref, doc) in enumerate(zip(cases, records(docs), strict=True), 1):
        if first and i > 120:
            break
        for mode in ("target", "generated"):
            start = 1 if mode == "target" else 113
            if i < start or (first and i >= start + 8):
                continue
            filename = f"{mode}_{i:03d}.json"
            path = out / filename
            if pilot and i < start + 8:
                if pilot["source"] != stamp or digest(path) != pilot["files"][filename]:
                    raise ValueError("Pilot drift")
            elif mode == "target":
                f = target / f"case_{i:04d}.json"
                case = read(f)
                if (
                    digest(f) != sealed[0]["files"][f.name]
                    or case["rank"] != i
                    or case["protocol"] != sealed[0]["protocol"]
                    or case["design"] != ref["design_id"]
                    or doc["design_id"] != case["design"]
                ):
                    raise ValueError("Target drift")
                result = supplied(doc, case, checked(margin, sealed[1]["files"], i))
                record_json(path, {"rank": i, "source": stamp, "data": result})
            else:
                d, g, r = [checked(roots[j], sealed[j]["files"], i) for j in (2, 3, 4)]
                if (
                    g["input"] != sealed[2]["files"][f"case_{i:03d}.json"]
                    or not g["design"] == r["design"] == ref["design_id"]
                ):
                    raise ValueError("Generated row drift")
                record_json(
                    path, {"rank": i, "source": stamp, "data": generated(d, g, r)}
                )
            row = read(path)
            if row["rank"] != i or row["source"] != stamp:
                raise ValueError("Wrong row")
            rows.append(row)
            files[filename] = digest(path)
        if i % 100 == 0:
            print(i, flush=True)
    if len(rows) != (16 if first else 888):
        raise ValueError("Wrong denominator")
    finish(out, "first" if first else "all", files, table(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "target", "margin", "draw", "grade", "readout", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
