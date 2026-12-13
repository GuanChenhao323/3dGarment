"""Check exported seam geometry for each verified autonomous prediction, counting failures."""

import argparse
from pathlib import Path

from audit_boundary_lengths import dependencies
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_geometry_controls import ARMS
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from verify_boundary_lengths import one

from sewable.gen.stitch_program import compact, expand

STAGES = ("metric", "mesh25", "mesh10")


def extract(m, d, v, b, s, g, z):
    if m in ("equal", "threshold", "raw"):
        trace = z["proof"][m]
        if "owner" in trace:
            return extract(trace["owner"], d, v, b, s, g, z)
        if m != "raw":
            return d["entries"][m], trace["initial"]["ops"]
    if m in ("post", "raw"):
        e = {
            "drawing": v["drafts"]["free"]["drawing"],
            "solution": v["solutions"]["free"]["equal"],
            "rules": [0] * len(v["rules"]),
        }
        if m == "raw":
            e["solution"] = {"step": {"solution": {}, "factor": 0.0}}
            return e, z["proof"]["raw"]["initial"]["ops"]
        return e, b["proof"]["free"]["initial"]["ops"]
    block = s["paths"]["plain"]
    k = block["owners"][m]
    proof = b["proof"]["late"] if k == "prior" else g["proof"]["plain"][k]
    return block["entries"][k], proof["initial"]["ops"]


def evaluate(records, out):
    z = records[-1]
    cache = {}
    values = {}
    for m in ARMS:
        sc = z["scores"][m]
        if not sc["verified"]:
            continue
        e, truth = extract(m, *records)
        obj = e["drawing"]["geometry"]
        step = e["solution"]["step"]
        # No predicted program for the unprojected control.
        ops = None if m == "raw" else expand(obj, e["rules"])
        key = compact([obj, step, ops, truth])
        if key not in cache:
            p = restore(parse_output(compact(obj), "geometry")[0], **step)
            if not len(truth) == len(p.stitches) == sc["matched"] or any(
                not residual(p, t) <= 3 for t in truth
            ):
                raise ValueError("Unverified source")
            cache[key] = one(p, ops, set(), truth, out)
        values[m] = cache[key]
    return values


def clean(v):
    return (
        "failure" not in v
        and not v["issues"]
        and not v["over"]
        and not v["threshold_changes"]
    )


def report(rows):
    table = []
    for m in ARMS:
        cohort = [r["values"][m] for r in rows if m in r["values"]]
        for stage in STAGES:
            v = [c[stage] for c in cohort]
            ok = [s for s in v if "failure" not in s]
            table.append(
                {
                    "support": "total",
                    "method": m,
                    "metric": stage,
                    "n": len(rows),
                    "verified": len(v),
                    "failures": len(v) - len(ok),
                    "issues": sum(bool(s["issues"]) for s in ok),
                    "warnings": sum(s["warnings"] for s in ok),
                    "matched": sum(s["matched"] for s in ok),
                    "over": sum(s["over"] for s in ok),
                    "affected": sum(bool(s["over"]) for s in ok),
                    "maximum_nm": max((s["max_nm"] for s in ok), default=0),
                    "changed": sum(s["threshold_changes"] for s in ok),
                    "passed": sum(map(clean, v)),
                    "all_pass": sum(all(map(clean, c.values())) for c in cohort),
                }
            )
    return {"exports.csv": table}


def run(draw, vec, base, source, grade, controls, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    part = "first" if first else "all"
    roots = [draw, vec, base, source, grade, controls]
    names = (
        "draw_geometry_controls",
        "draw_panel_vectors",
        "grade_panel_vectors",
        "draw_signed_feed",
        "grade_signed_feed",
        "grade_geometry_controls",
    )
    locks = [
        inputs(p, part if i in (0, 5) else "all", k)[1]
        for i, (p, k) in enumerate(zip(roots, names, strict=True))
    ]
    marks = [digest(p / "protocol.json") for p in roots]
    if read(controls / "protocol.json")["inputs"] != marks[:-1]:
        raise ValueError("Different scores")
    out.mkdir(exist_ok=True, parents=True)
    deps = dependencies()
    deps["helpers"].update(
        signature(
            (
                *names,
                "audit_boundary_lengths",
                "verify_boundary_lengths",
                "trace_generated_assembly",
                "solve_local_seam_graph",
            )
        )
    )
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "inputs": marks,
            "export": digest(Path("sewable/compile/dxf.py")),
            **deps,
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        records = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        hashes = [h[name] for h in locks]
        if records[-1]["input"] != hashes[:-1]:
            raise ValueError("Different cases")
        f = out / name
        if not f.exists():
            record_json(
                f,
                {
                    "rank": i,
                    "source": stamp,
                    "input": hashes,
                    "values": evaluate(records, out),
                },
            )
        row = read(f)
        if row["source"] != stamp or row["rank"] != i or row["input"] != hashes:
            raise ValueError("Stale export")
        files[name] = digest(f)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("draw", "vec", "base", "source", "grade", "controls", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
