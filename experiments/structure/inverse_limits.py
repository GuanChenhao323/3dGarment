"""Reconstruct the supplied commands and localize obstructions on rewired drawings."""

import argparse
import json
from pathlib import Path

import torch
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import optimize, restore
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from solve_local_seam_graph import residual

from experiments.structure import grade_condition_vertices as blend
from experiments.structure import grade_residual_gathers as amounts
from experiments.structure import inverse_ports as model
from sewable.gen.stitch_program import compact, expand

base = model.base
old = model.old
s = model.d.s
bar = model.parent
STUDY = model.STUDY + "/limits"
SPEC = Path("docs/inverse-limits.md")
FULL = "6dc1c149c8deb09bf827c395c2769c8e090f6cd9b951697ebaf18252b6b5c81b"
BLEND = "4614ccd1bf32a7a72a50d1bfefd862e17274ca265da1a65861f006ff3dfe711b"
READ = "bd83ce5251b0856a6c4596f15a63b8711a6ec26ab87f9a54a35d8afc8624fd42"


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": model.protocol(features, paired, refs),
        "solver": bar.protocol(features, paired, refs),
        "results": [FULL, READ, BLEND],
        "blend": blend.protocol(features, paired, refs),
        "reader": amounts.protocol(features, paired, refs),
    }


def classify(b, z):
    if b != "screen":
        if z["verified"] or not z["over"]:
            raise ValueError("Inconsistent feasibility bound")
        return b
    if z["verified"]:
        return "passed"
    if z["over"]:
        return "residual"
    return "cut" if z["t1_fail"] else "other"


def audit(entry, rec):
    obj = model.rewired(entry["drawing"]["geometry"], rec["wires"])
    p = parse_output(compact(obj), "geometry")[0]
    trace = old.as_trace(rec["detail"]["initial"])
    ops = old.declarations(p, trace["oracle"])
    if len(ops) != len(trace["oracle"]):
        raise ValueError("Missing oracle")
    for name, z in rec["scores"].items():
        q = restore(p, **rec["detail"][name]["solution"]["step"])
        bad = set(old.compare(q, trace["oracle"]))
        before = set(trace["before"])
        if (
            len(bad),
            len(before - bad),
            len(bad - before),
            int(bool(old.failures(q))),
        ) != tuple(z[k] for k in ("over", "fixed", "harmed", "t1_fail")):
            raise ValueError("Wrong solution")
    hard = optimize(p, ops, turn=True, hard=True)
    radius = None if hard is None else hard["radius"]
    b = bar.barriers(p, ops, radius is None or radius > 10.00001)
    reason = classify(b["reason"], rec["scores"]["declared"])
    return {
        "radius": radius,
        "details": b,
        "reason": reason,
        "kinds": sorted({ops[j][0] for j in b["free"]}),
    }


def rows(features, root, paired, refs, ids):
    src = s.sources(features, root, paired)
    paths = []
    for k, h, stamp in [
        (model.STUDY, FULL, model.protocol(features, paired, refs)),
        (blend.STUDY, BLEND, blend.protocol(features, paired, refs)),
        (amounts.STUDY, READ, amounts.protocol(features, paired, refs)),
        (amounts.model.STUDY, amounts.DRAW, amounts.model.protocol(features, paired)),
    ]:
        v = s.verify(root / k, h)
        if read(v[0] / "protocol.json") != stamp:
            raise ValueError("Source drift")
        paths.append(v)
    for i in ids:
        rec, b, a, new = [checked(*v, i) for v in paths]
        key = f"case_{i:03d}.json"
        head, e, codes, proof, _ = s.case(src, i)
        if (
            rec["input"][1:] != proof
            or head not in (0, 1)
            or a["input"][0] != paths[3][1][key]
            or not rec["group"] == a["group"] == b["group"]
        ):
            raise ValueError("Broken provenance")
        if b["scores"]["BP"]["joint"] != a["scores"]["program"]["on_program"]:
            raise ValueError("Different control")
        eligible = {}
        if any(z["eligible"] for z in a["scores"].values()):
            obj = e["drawing"]["geometry"]
            p = parse_output(compact(obj), "geometry")[0]
            q = restore(p, **e["solutions"]["program"]["step"])
            for k, cmd in {"program": codes["program"], **new["codes"]}.items():
                if not a["scores"][k]["eligible"]:
                    continue
                ops = expand(obj, cmd)
                eligible[k] = sorted({o[0] for o in ops if residual(q, o) > 3})
        yield {
            "rank": i,
            "input": [v[1][key] for v in paths],
            "tag": rec["tag"],
            "eligibility": eligible,
            "limits": audit(e, rec) if rec["wires"] is not None else None,
            "novel": rec["novel"],
            "unseen": rec["unseen"],
        }


def tables(result):
    out = []
    for scope, n in (
        ("all", 500),
        ("membership", 59),
        ("partners", 51),
        ("novel", 42),
        ("unseen", 111),
    ):
        r = [x for x in result if scope == "all" or x["tag"] == scope or x.get(scope)]
        if len(r) != n:
            raise ValueError("Population drift")
        v = [x["limits"] for x in r if x["limits"]]
        out.append(
            {
                "scope": scope,
                "n": n,
                "wired": len(v),
                **{
                    k: sum(y["reason"] == k for y in v)
                    for k in (
                        "free",
                        "fixed",
                        "closure",
                        "coupled",
                        "passed",
                        "residual",
                        "cut",
                        "other",
                    )
                },
                **{"free_" + k: sum(k in y["kinds"] for y in v) for k in bar.KINDS},
            }
        )
    elig = []
    for name in amounts.METHODS:
        v = [r["eligibility"][name] for r in result if name in r["eligibility"]]
        elig.append(
            {
                "method": name,
                "eligible": len(v),
                "satisfied_after_relabel": sum(not x for x in v),
                **{k: sum(k in x for x in v) for k in bar.KINDS},
            }
        )
    return {"inverse_limits.csv": out, "residual_gather_failures.csv": elig}


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not result:
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
