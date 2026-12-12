"""Decompose paired verification transitions for a fixed policy and two drawing losses."""

import argparse
from pathlib import Path

from draw_port_stream import archive, checked
from free_boundary_lengths import restore
from grade_port_stream import score_archive
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from score_stitch_vertex import compare
from seam_fragments import signature
from solve_shared_lengths import groups
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

TYPES = ("seam_equal", "ease", "gather")


def count_ops(ops, before, after):
    if not (before | after) <= set(range(len(ops))) or any(
        op[0] not in TYPES for op in ops
    ):
        raise ValueError("Unknown address")
    v = {}
    for t in TYPES:
        indices = {i for i, op in enumerate(ops) if op[0] == t}
        v[t + "_n"] = len(indices)
        for k, s in (
            ("fixed", before - after),
            ("harmed", after - before),
            ("both", before & after),
        ):
            v[t + "_" + k] = len(indices & s)
    return v


def flags(a, b, raw, proof, diag):
    # Compare both drawings to the same reference addresses, before and after rematching.
    same = int(
        raw["correspondence"] == proof["initial"]["correspondence"]
        and raw["ops"] == proof["initial"]["ops"]
    )
    stable = int(
        same
        and a["complete"]
        and b["complete"]
        and all(x["lost"] == x["reassigned"] == 0 for x in (a, b))
    )
    if stable and (a["fixed_after"] != a["over"] or b["fixed_after"] != b["over"]):
        raise ValueError("Changed operations")
    out = {
        "same_initial": same,
        "stable_complete": stable,
        "old_t2": a["t2"],
        "new_t2": b["t2"],
        "old_strict": a["strict"],
        "new_strict": b["strict"],
        "old_verified": a["verified"],
        "new_verified": b["verified"],
        "old_complete": a["complete"],
        "new_complete": b["complete"],
        "old_over": a["fixed_after"],
        "new_over": b["fixed_after"],
        "eliminated": int(a["fixed_after"] > 0 and b["fixed_after"] == 0),
        "introduced": int(a["fixed_after"] == 0 and b["fixed_after"] > 0),
    }
    if a["complete"]:
        for head in ("paired", "direct"):
            out[head + "_feasible"] = diag[head]["feasible"]
    else:
        out["paired_feasible"] = out["direct_feasible"] = 0
    return out


def evaluate(a, s, c, d, r, f):
    x, y = r["paired"], r["direct"]
    if (
        not x["valid"]
        or not y["valid"]
        or not a["paired"]["geometry"]["stitches"]
        == d["direct"]["drawing"]["geometry"]["stitches"]
    ):
        raise ValueError("Requires identical generated pairings")
    tr = c["trace"]["paired"]
    row = flags(x, y, tr, r["proof"]["direct"], f)
    sets = []
    for drawing, solution, old in (
        (a["paired"], s["paths"]["paired"]["program"], x),
        (d["direct"]["drawing"], d["direct"]["solution"], y),
    ):
        p = parse_output(compact(drawing["geometry"]), "geometry")[0]
        q = restore(p, **solution["step"])
        over = compare(q, tr["ops"])
        if len(over) != old["fixed_after"]:
            raise ValueError("Different fixed violation count")
        sets.append(over)
    row.update(count_ops(tr["ops"], *sets))
    return row


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for label, subset in (
            ("all", g),
            ("stable_complete", [r for r in g if r["counts"]["stable_complete"]]),
        ):
            for key in ("all", "t2", "verified"):
                for sign in [0] if key == "all" else [1, -1, 0]:
                    h = [
                        r["counts"]
                        for r in subset
                        if key == "all"
                        or r["counts"]["new_" + key] - r["counts"]["old_" + key] == sign
                    ]
                    table.append(
                        {
                            "support": tag,
                            "subset": label,
                            "metric": key,
                            "change": sign,
                            "n": len(h),
                            **{k: sum(r[k] for r in h) for k in g[0]["counts"]},
                        }
                    )
    return table


def run(old, raw, solve, pred, grade, diagnostic, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    _, of = archive(old, "predict_stitch_vertex")
    orig, rf = score_archive(raw, "score_stitch_vertex")
    sol, sf = archive(solve, "solve_stitch_vertex")
    draws, pf = archive(pred, "predict_reachable_vertex")
    scores, gf = score_archive(grade, "grade_reachable_vertex")
    diag, df = score_archive(diagnostic, "audit_vertex_feasibility")
    if (
        orig["input"] != digest(old / "protocol.json")
        or sol["input"] != orig["input"]
        or draws["vertex"] != digest(old / "all/done.json")
        or draws["solve"] != digest(solve / "all/done.json")
        or scores["input"] != digest(pred / "protocol.json")
        or scores["raw"] != digest(raw / "all/done.json")
        or diag["input"] != digest(pred / "all/done.json")
        or diag["anchor"] != scores["raw"]
        or diag["budget"] != 10
    ):
        raise ValueError("Different experiment")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "grade_port_stream",
                    "draw_port_stream",
                    "free_boundary_lengths",
                    "score_stitch_vertex",
                    "score_stitch_program",
                    "solve_shared_lengths",
                    "summarize_visual_mates",
                )
            ),
            "grade": digest(grade / "all/done.json"),
            "audit": digest(diagnostic / "all/done.json"),
            "solve": digest(solve / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    result = {}
    rows = []
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        a, c, s, d, r, f = [
            checked(k, files, i)
            for k, files in (
                (old, of),
                (raw, rf),
                (solve, sf),
                (pred, pf),
                (grade, gf),
                (diagnostic, df),
            )
        ]
        if not (
            c["prediction"] == s["prediction"] == of[name] == d["vertex"]
            and r["input"] == pf[name]
            and r["unseen"] == c["unseen"] == f["unseen"]
            and f["complete"] == r["paired"]["complete"]
        ):
            raise ValueError("Changed rank")
        path = out / name
        if not path.exists():
            record_json(
                path,
                {
                    "source": stamp,
                    "rank": i,
                    "unseen": r["unseen"],
                    "counts": evaluate(a, s, c, d, r, f),
                },
            )
        row = read(path)
        if row["rank"] != i or row["source"] != stamp or row["unseen"] != r["unseen"]:
            raise ValueError("Wrong cache")
        rows.append(row)
        result[name] = digest(path)
    folder = out / ("first" if first else "all")
    folder.mkdir(exist_ok=True)
    write(folder / "summary.csv", summarize(rows))
    record_json(
        folder / "done.json",
        {"source": stamp, "files": result, "summary": digest(folder / "summary.csv")},
    )
    print("complete", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "raw", "solve", "pred", "grade", "diagnostic", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
