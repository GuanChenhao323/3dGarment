"""Classify residuals in the complete correspondences selected under Open."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from evaluate_open_guidance import METHODS
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact, expand


def trace(row, m):
    score = row["scores"][m]
    if not score["complete"]:
        return []
    entry = row["draw"][m]
    obj = entry["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **entry["solutions"]["program"]["step"])
    lookup = {pair(*o[1:3]): o for o in expand(obj, row["rules"])}
    failures = []
    for j, op in enumerate(row["proof"][m]["initial"]["ops"]):
        if residual(q, op) <= 3:
            continue
        a = lookup[pair(*op[1:3])]
        failures.append(
            {
                "index": j,
                "truth": op[0],
                "prediction": a[0],
                "correct_gather_side": int(op[0] == a[0] == "gather" and op[1] == a[1]),
                "declared_pass": int(residual(q, a) <= 3),
            }
        )
    if len(failures) != score["over"]:
        raise ValueError("Wrong residuals")
    return failures


def run(paths, late, out):
    _, sf = inputs(paths, "all", "score_guided_openings")
    lm, lf = inputs(late, "all", "evaluate_open_guidance")
    if not out.resolve().is_relative_to(Path.home().resolve()) or lm["paths"] != digest(
        paths / "all/done.json"
    ):
        raise ValueError("Wrong paths")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **lm["helpers"],
                **signature(
                    (
                        "score_guided_openings",
                        "evaluate_open_guidance",
                        "solve_local_seam_graph",
                        "free_boundary_lengths",
                    )
                ),
            },
            "late": digest(late / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    sealed = {}
    for name in sorted(k for k in lf if k.startswith("case_")):
        i = int(name[5:8])
        s = checked(paths, sf, i)
        r = checked(late, lf, i)
        if r["path"] != sf[name] or not s["unseen"] or s["population"] != "other":
            raise ValueError("Changed population")
        info = {m: trace(r, m) for m in METHODS}
        record_json(
            out / name, {"rank": i, "source": stamp, "input": lf[name], "issues": info}
        )
        sealed[name] = digest(out / name)
        rows.append((s, r["scores"], info))
    if len(rows) != 93:
        raise ValueError("Missing inputs")
    table = []
    for split in (0, 1):
        g = [z for z in rows if z[0]["novel"] == split]
        for m in METHODS:
            issues = [h for _, _, v in g for h in v[m]]
            table.append(
                {
                    "support": "unseen_other",
                    "method": m,
                    "n": len(rows),
                    "subset": "new" if split else "known",
                    "designs": len(g),
                    "plain_oriented": sum(
                        s["plain"]["mean"]["oriented"] for s, _, _ in g
                    ),
                    "open_oriented": sum(
                        s["open"]["mean"]["oriented"] for s, _, _ in g
                    ),
                    "complete": sum(r[m]["complete"] for _, r, _ in g),
                    "over": len(issues),
                    "declared_pass": sum(h["declared_pass"] for h in issues),
                    "missed_gather": sum(
                        h["truth"] == "gather" and h["prediction"] == "seam_equal"
                        for h in issues
                    ),
                    "aligned_gather": sum(h["correct_gather_side"] for h in issues),
                    "ease_as_gather": sum(
                        h["truth"] == "ease" and h["prediction"] == "gather"
                        for h in issues
                    ),
                }
            )
    finish(out, "all", sealed, {"issues.csv": table})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paths", "late", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
