"""Check whether a common tighter ease step changes the paired numerical effect."""

import argparse
import json
from pathlib import Path

from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from refine_directed_ease import refine
from rematch_coupled_images import audit
from score_coupled_images import cohort, displacement, records
from score_stitch_program import checked as check
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from trace_sparse_repairs import seam_checks

from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

METHODS = ("typed", "original")
KEYS = ("t2", "verified", "joint", "over", "t1_fail", "iou_ppm", "f1_ppm")


def compute(case, ref, doc):
    methods = case["proof"]["target"]["methods"]
    rows = case["rows"]["target"]
    origin, truth, error = parse_output(target_of(doc), "program")
    if error or methods["original"]["ops"] != truth:
        raise ValueError("Different declaration")
    gap = int(
        rows["original"]["verified"]
        and not rows["typed"]["verified"]
        and rows["typed"]["full_rule"]
        and rows["typed"]["t2"]
    )
    states = {}
    proof = {}
    exceptions = []
    context = None
    for k in METHODS:
        data = methods[k]
        p = origin.copy()
        for name, vertices in methods[data["owner"]]["vertices"].items():
            p.panels[name].vertices[:] = vertices
            p.panels[name].sync_edges()
        before = {key: rows[k][key] for key in KEYS}
        if sum(int(residual(p, t) > 3) for t in truth) != before["over"]:
            raise ValueError("Changed original residuals")
        ops = data["ops"]
        q = refine(origin, p, ops)
        moved = int(q is not p)
        after = before.copy()
        if moved or (gap and k == "typed"):
            if context is None:
                gt, graph = reference(ref)
                g, info = intent_transfer(origin, gt, graph)
                if compact(info["per_stitch"]) != compact(
                    case["proof"]["target"]["initial"]
                ):
                    raise ValueError("Different transfer")
                context = (gt, graph, g, info)
            gt, graph, g, info = context
            if gap and k == "typed":
                report = check(p, g)[0]
                checks = seam_checks(report["items"])
                for t, u in zip(truth, ops, strict=True):
                    if residual(p, t) <= 3:
                        continue
                    if t[:3] != u[:3] or t[0] != "ease":
                        raise ValueError("Unexpected error mechanism")
                    d, r = [p.edge(tuple(x)).length() for x in t[1:3]]
                    item = checks[pair(*t[1:3])]
                    exceptions.append(
                        {
                            "warn": int(item["status"] == "warn"),
                            "swapped": int(d < r),
                            "cap": round(t[3] * 1000),
                            "read": round(u[3] * 1000),
                            "own_um": round(residual(p, u) * 1000),
                            "reference_um": round(residual(p, t) * 1000),
                            "after_um": round(residual(q, t) * 1000),
                            "cleared": int(residual(q, t) <= 3),
                        }
                    )
            if moved:
                if displacement(origin, q) > 10.00001:
                    raise ValueError("Extra movement")
                report, _, seen = check(q, g)
                post, trace = audit(q, gt, graph, info["per_stitch"])
                t2 = int(len(seen) == len(truth) and t2_from_report(report))
                over = sum(int(residual(q, t) > 3) for t in truth)
                cut = int(report["summary"]["T1"]["status"] == "fail")
                verified = int(
                    t2
                    and not cut
                    and not over
                    and post["post_directed"]
                    and post["same_match"] == len(truth)
                )
                after = {
                    "t2": t2,
                    "verified": verified,
                    "joint": verified * rows[k]["full_rule"],
                    "over": over,
                    "t1_fail": cut,
                    "iou_ppm": post["iou_ppm"],
                    "f1_ppm": post["f1_ppm"],
                }
                proof[k] = {
                    "vertices": {n: z.vertices.tolist() for n, z in q.panels.items()},
                    "post": trace,
                }
        states[k] = {"before": before, "after": after, "moved": moved}
    return {"states": states, "gap": gap, "exceptions": exceptions, "proof": proof}


def tables(rows):
    table = []
    for tag, seq in (
        ("all", rows),
        ("unflagged", [v for v in rows if not v["flagged"]]),
        ("gap", [v for v in rows if v["gap"]]),
    ):
        if not seq:
            continue
        for stage in ("before", "after"):
            for k in METHODS:
                group = [r["states"][k] for r in seq]
                v = {key: sum(r[stage][key] for r in group) for key in KEYS}
                for key in ("iou_ppm", "f1_ppm"):
                    v[key] = round(v[key] / len(group))
                for key in ("verified", "t2", "joint"):
                    diff = [r[stage][key] - r["before"][key] for r in group]
                    v[key + "_gain"] = diff.count(1)
                    v[key + "_loss"] = diff.count(-1)
                    gap = [
                        r[stage][key] - other["states"]["typed"][stage][key]
                        for r, other in zip(group, seq, strict=True)
                    ]
                    v[key + "_better"] = gap.count(1)
                    v[key + "_worse"] = gap.count(-1)
                table.append(
                    dict(
                        support=tag,
                        stage=stage,
                        method=k,
                        n=len(seq),
                        moved=sum(r["moved"] for r in group) if stage == "after" else 0,
                        **v,
                    )
                )
    seams = [s for r in rows for s in r["exceptions"]]
    z = dict(
        n=len(seams),
        designs=sum(r["gap"] for r in rows),
        **{k: sum(s[k] for s in seams) for k in ("warn", "swapped", "cleared")},
    )
    for k in ("cap", "read", "own_um", "reference_um", "after_um"):
        vals = [s[k] for s in seams]
        z[k + "_min"] = min(vals, default="")
        z[k + "_max"] = max(vals, default="")
    return {"margin.csv": table, "boundary.csv": [z]}


def run(paired, refs, target, flags, out, first):
    cases = cohort(paired, refs)
    f = paired / "program.val.jsonl"
    old = read(target / "protocol.json")
    done = read(target / "all.json")
    flag = read(flags / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or digest(f) != old["source"]
        or old["refs"] != digest(refs)
        or old["helpers"] != signature(old["helpers"])
        or done["protocol"] != digest(target / "protocol.json")
        or read(flags / "protocol.json")["target"] != digest(target / "all.json")
        or flag["source"] != digest(flags / "protocol.json")
    ):
        raise ValueError("Wrong inputs")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "target": digest(target / "all.json"),
            "flags": digest(flags / "all/done.json"),
            "helpers": signature(
                (
                    "refine_directed_ease",
                    "solve_local_seam_graph",
                    "score_stitch_program",
                    "rematch_coupled_images",
                    "guard_cut_geometry",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else read(out / "first/done.json")
    results = []
    files = {}
    for i, (ref, doc) in enumerate(zip(cases, records(f), strict=True), 1):
        if first and i > 8:
            break
        name = f"case_{i:03d}.json"
        path = target / f"case_{i:04d}.json"
        case = read(path)
        old_row = checked(flags, flag["files"], i)
        if (
            digest(path) != done["files"][path.name]
            or case["rank"] != i
            or case["protocol"] != done["protocol"]
            or case["design"] != ref["design_id"]
            or any(
                doc[k] != ref[k] for k in ("images", "design_id", "garment_id", "split")
            )
        ):
            raise ValueError("Changed input")
        if pilot and i <= 8:
            row = checked(out, pilot["files"], i)
        else:
            row = dict(
                rank=i,
                source=stamp,
                flagged=old_row["flagged"],
                **compute(case, ref, doc),
            )
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        results.append(row)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, tables(results))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "target", "flags", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
