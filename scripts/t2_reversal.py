"""Decompose the T2 reversal on sealed predictions without reassigning any edges."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_cone import matching
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_stitch_program import checked as recheck
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.constraints import Constraint, ConstraintGraph
from sewable.eval.sewability import t2_from_report
from sewable.gen.stitch_program import compact

ARMS = ("feedback", "uniform")
SOURCES = {"feedback_draw": "draw_feedback", "feedback_grade": "grade_feedback"}
CAUSES = (
    "matched",
    "fallback",
    "structural",
    "missing",
    "fallback_only",
    "matched_only",
    "both",
)
METRICS = ("t2", "strict", "verified", "no_fallback_failure")


def summarize(matched, fallback, structural, missing):
    m, f = bool(matched), bool(fallback)
    guard = not structural and not missing
    return dict(
        zip(
            CAUSES,
            map(
                int,
                (
                    m,
                    f,
                    structural,
                    missing,
                    guard and f and not m,
                    guard and m and not f,
                    m and f,
                ),
            ),
            strict=True,
        )
    )


def recover(p, tr):
    ops = {pair(*op[1:3]): op for op in tr["ops"]}
    if len(ops) != len(tr["ops"]):
        raise ValueError("Duplicate matched seam")
    graph = ConstraintGraph()
    for s, t in zip(p.stitches, tr["correspondence"], strict=True):
        ab = pair(s.a, s.b)
        r = ops.get(ab, ["seam_equal", s.a, s.b])
        if (ab in ops) != (t["source"] == "gt_match") or r[0] != t["type"]:
            raise ValueError("Different transfer")
        args = {"a": tuple(r[1]), "b": tuple(r[2])}
        if len(r) == 4:
            args["r" if r[0] == "gather" else "r_max"] = r[3]
        graph.add(Constraint(r[0], args, "derived"))
    return graph, set(ops)


def replay(pred, grade, k):
    item = pred["entries"][pred["owners"][k]]
    s = grade["scores"][k]
    if not s["valid"]:
        raise ValueError("Unexpected invalid output in frozen cohort")
    p = parse_output(compact(item["drawing"]["geometry"]), "geometry")[0]
    g, matched = recover(p, grade["proof"][k]["initial"])
    q = restore(p, **item["solution"]["step"])
    report, valid, seen = recheck(q, g)
    keys = {pair(u.a, u.b) for u in p.stitches}
    if (
        len(keys) != len(p.stitches)
        or len(matched) != s["matched"]
        or not matched <= keys
    ):
        raise ValueError("Invalid map")
    missing = not matched or keys != seen
    failed = seen - valid
    structural = any(
        r["status"] == "fail"
        and (
            r["level"] == "T0"
            or (
                r["level"] == "T2"
                and r["check"] not in ("seam_length", "gather_ratio", "ease_ratio")
            )
        )
        for r in report["items"]
    )
    causes = summarize(failed & matched, failed - matched, structural, missing)
    if (
        s["t2"] != int(not missing and t2_from_report(report))
        or s["t2"] != int(not (structural or failed or missing))
        or s["strict"] != s["t2"] * s["complete"]
    ):
        raise ValueError("Could not reproduce T2")
    return {
        **{f: s[f] for f in ("complete", "t2", "strict", "verified")},
        **causes,
        "no_fallback_failure": s["t2"] + causes["fallback_only"],
        "matched_bad": len(failed & matched),
        "fallback_bad": len(failed - matched),
    }


def tables(rows):
    pairs = []
    counts = []
    groups = {"all": rows}
    for i, label in enumerate(("neither", "uniform", "feedback", "both")):
        groups[label] = [
            r
            for r in rows
            if 2 * r["feedback"]["complete"] + r["uniform"]["complete"] == i
        ]
    groups["same"] = [r for r in rows if r["same"]]
    for label, g in groups.items():
        for f in METRICS:
            delta = [r["feedback"][f] - r["uniform"][f] for r in g]
            pairs.append(
                {
                    "support": label,
                    "metric": f,
                    "n": len(g),
                    **{k: sum(r[k][f] for r in g) for k in ARMS},
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                    "net": sum(delta),
                }
            )
        for k, other in (ARMS, ARMS[::-1]):
            a = [r[k] for r in g if not r[k]["t2"] and r[other]["t2"]]
            counts.append(
                {
                    "support": label,
                    "failed": k,
                    "n": len(a),
                    **{
                        t: sum(d[t] for d in a)
                        for t in (*CAUSES, "matched_bad", "fallback_bad")
                    },
                }
            )
    if len(rows) == 500 and [(r["gain"], r["loss"]) for r in pairs[:3]] != [
        (31, 85),
        (25, 8),
        (25, 7),
    ]:
        raise ValueError("Changed paired outcomes")
    return {"reversal_pairs.csv": pairs, "reversal_losses.csv": counts}


def run(root, first, published):
    private(root)
    out = root / "t2_reversal"
    (m, f), (g, idx) = [inputs(root / k, "all", v) for k, v in SOURCES.items()]
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if g["sources"]["feedback_draw"] != hashes["feedback_draw"] or m["plan"] != digest(
        Path("docs/closure-feedback.md")
    ):
        raise ValueError("Changed inputs")
    meta = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "sources": hashes,
        "plan": digest(Path("docs/t2-reversal.md")),
        "helpers": {
            **g["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_cone",
                    "free_boundary_lengths",
                    "marginal_draw",
                    "trace_sparse_repairs",
                )
            ),
        },
        "checker": digest(Path("sewable/check/t2_seams.py")),
    }
    if published:
        prev, ff = inputs(out, "all", Path(__file__).stem)
        if prev != meta:
            raise ValueError("Different code")
        rows = [checked(out, ff, i) for i in range(1, 501)]
        for name, t in tables(rows).items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Different aggregate")
        print("Verified T2 reversal")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        d = checked(root / "feedback_draw", f, i)
        old = checked(root / "feedback_grade", idx, i)
        name = f"case_{i:03d}.json"
        if old["input"]["feedback_draw"] != f[name]:
            raise ValueError("Unpaired")
        rows.append(
            {
                "rank": i,
                "input": [f[name], idx[name]],
                "same": int(matching(old, ARMS[0]) == matching(old, ARMS[1])),
                **{k: replay(d, old, k) for k in ARMS},
            }
        )
        if i % 25 == 0:
            print("replayed", i, flush=True)
    data = tables(rows)
    seal(out, meta, rows, first, data)
    for t in data.values():
        print(render(t).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
