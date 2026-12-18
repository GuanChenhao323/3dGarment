"""Attribute losses to edited or neighbouring requests, conditional on prior verification."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_ease_endpoint import ARMS
from marginal_draw import seal
from measure_ease_sensitivity import direct, trace
from paired8_transfer import load_sources, reconstruct
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, vertices

from sewable.gen.stitch_program import compact

FILES = {
    "ease_endpoint_grade": "grade_ease_endpoint",
    "ease_endpoint": "project_ease_endpoint",
    "ease_origins": "trace_ease_sources",
}
CATEGORIES = ("plain", "gather", "side", "amount", "compatible", "adjacent", "other")


def classify(op, rule, donor, shared):
    if op[0] != "ease":
        return "adjacent" if shared else "other"
    kind, _, u, length = rule
    if kind != "ease":
        return "plain" if kind == "seam_equal" else "gather"
    if tuple(op[1]) != tuple(donor):
        return "side"
    return (
        "compatible"
        if agreement(kind, u, length, op, tuple(donor)).get("three", 0)
        else "amount"
    )


def causes(p, ops, truth, links, ease):
    _, bad, n = trace(p, links, truth, ease)
    if n != len(links) or n != len(truth):
        raise ValueError("Original success missing joins")
    mapping = {pair(*op[1:3]): op for op in ops}
    forced = {
        v
        for op in ops
        if op[0] == "ease"
        for addr in op[1:3]
        for v in vertices(p, tuple(addr))
    }
    out = []
    for j in sorted(bad):
        s = p.stitches[j]
        gt = links[j]["gt"]
        t = truth[pair(*gt)]
        a, b = direct(s.a, s.b, *gt, t)
        op = mapping[pair(a, b)]
        touch = any(v in forced for u in (a, b) for v in vertices(p, u))
        cause = classify(op, t, a, touch)
        out.append({"j": j, "cause": cause, "satisfied": int(residual(p, op) <= 3)})
    return out


def explain(row, d, meta, base, g, texts, ref, i):
    losses = {}
    for k in ARMS:
        before, after = [row["scores"][k][name] for name in ("interval", "endpoint")]
        if not (before["verified"] and not after["verified"]):
            continue
        arm, policy = k.split("_")
        orig = parse_output(texts[arm][i - 1], arm)[0]
        r = d["outputs"][k]
        p, ops = reconstruct(orig, {"new": r}, "new")
        q, old = reconstruct(orig, base["drawings"][arm]["variants"], policy)
        links = g["proof"][arm]["initial"]
        truth = expected(*reference(ref))
        ease = {pair(e["a"], e["b"]): e for e in meta["ease"]}
        if compact(old) != compact(ops) or trace(q, links, truth, ease)[1]:
            raise ValueError("Original records disagree")
        found = causes(p, ops, truth, links, ease)
        if len(found) != after["over"]:
            raise ValueError("Residual drift")
        losses[k] = {
            "errors": found,
            "cut": after["t1_fail"],
            "t2_fail": 1 - after["t2"],
            "remapped": int(bool(after["lost"] + after["reassigned"])),
            "own": after["own"],
            "sole": int(all(x["cause"] == "plain" for x in found) and bool(found)),
        }
    return losses


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Incomplete")
    report = []
    for k in ARMS:
        part = [r["losses"][k] for r in rows if k in r["losses"]]
        errors = [z for x in part for z in x["errors"]]
        count = Counter(x["cause"] for x in errors)
        report.append(
            {
                "arm": k,
                "designs": len(part),
                "with_over": sum(bool(x["errors"]) for x in part),
                **{
                    u: sum(x[u] for x in part)
                    for u in ("cut", "t2_fail", "remapped", "own", "sole")
                },
                "seams": len(errors),
                "predicted_pass": sum(x["satisfied"] for x in errors),
                **{c: count[c] for c in CATEGORIES},
            }
        )
    return {"ease_endpoint_losses.csv": report}


def run(root, val, adr, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, _, e = [x[0] for x in src.values()]
    hashes, get, _, cases, texts, refs_all = load_sources(val, adr, refs)
    if not (
        h["ease_endpoint_grade"]
        == "ac65b8f48b68c9de258d4520e3d1818746b35ec2c0244eceeb8d1f5d31ee1bf3"
        and m["models"] == hashes
        and e["refs"] == digest(refs)
        and all(m["sources"][k] == h[k] for k in ("ease_origins", "ease_endpoint"))
    ):
        raise ValueError("Archive changed")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {**m["helpers"], **signature(tuple(FILES.values()))},
    }
    out = root / "ease_endpoint_losses"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different published results")
        print("Verified loss attribution")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        r, d, meta = [checked(root / k, f, i) for k, (_, f) in src.items()]
        base, g, z = get(i)
        if (
            any(
                r["input"][k] != v
                for k, v in {**z, **sig}.items()
                if k != "ease_endpoint_grade"
            )
            or cases[i - 1]["design_id"] != refs_all[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired records")
        rows.append(
            {
                "rank": i,
                "input": sig,
                "losses": explain(r, d, meta, base, g, texts, refs_all[i - 1], i),
            }
        )
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "val", "adr", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
