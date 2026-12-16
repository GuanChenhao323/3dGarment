"""Diagnose the lower-boundary atom. Never edit predictions."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_shortening_decision import U, cost
from free_boundary_lengths import restore
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def test_rows(v, d, t, g, probe, b):
    selected = [
        x
        for x in t["changes"]
        if x["method"] == "shortening" and x["metric"] == "modal"
    ]
    if not selected:
        return []
    entries = [d["entries"][d["owners"][k]] for k in ("median", "shortening")]
    current = entries[1]
    obj = current["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    q = restore(p, **current["solution"]["step"])
    out = []
    for x in selected:
        i = x["position"]
        detail = g["results"]["shortening"]["details"][i]
        j = detail["index"]
        o = b["proof"]["late"]["initial"]["ops"][i]
        side = obj["stitches"][j][:2].index(o[1])
        old, new = [z["rules"][j] for z in entries]
        if (
            o[0] != "gather"
            or abs(o[3] - 1.1) > 1e-6
            or old[1] != side
            or new[1] != side
        ):
            raise ValueError("Wrong cohort")
        a = v["drafts"]["free"]["before"][j]
        donor, r = a[side], a[1 - side]
        prob = np.exp(probe["probabilities"]["image"][j][side])
        c = cost(donor, r)
        risks = c @ prob
        k = int(abs(U - 1 / new[2]).argmin())
        if abs(U[k] - 1 / new[2]) > 1e-10 or risks[k] > risks.min() + 1e-12:
            raise ValueError("Changed decision")
        y = abs(1 / new[2] - 1 / o[3])
        error = donor * y
        final = q.edge(o[1]).length() * y
        if int(residual(q, o) > 3) != x["after"]:
            raise ValueError("Final replay")
        out.append(
            {
                "position": i,
                "harm": x["harm"],
                "median_boundary": int(abs(old[2] - 1.1) < 1e-8),
                "boundary_mode": int(prob.argmax() == 0),
                "interior": int(k > 0),
                "zero_cost": int(c[k, 0] < 1e-10),
                "risk_reduced": int(risks[k] < risks[0] - 1e-12),
                "raw_over": int(error > 3),
                "raw_gap": int(3 < error <= 6),
                "draft_over": int(residual(p, o) > 3),
                "final_over": x["after"],
                "final_gap": int(3 < final <= 6),
                "compatible": int(detail["fraction"] < 1e-10),
                "severe": int(detail["fraction"] > 0.1 + 1e-9),
            }
        )
    return out


def run(vec, base, probe, root, first):
    out = root / "boundary"
    sources = (
        vec,
        root / "decision",
        root / "transitions",
        root / "decision_grade",
        probe,
        base,
    )
    names = (
        "draw_panel_vectors",
        "draw_shortening_decision",
        "trace_shortening_changes",
        "grade_shortening_decision",
        "probe_feed_images",
        "grade_panel_vectors",
    )
    meta, ff = zip(
        *(inputs(p, "all", s) for p, s in zip(sources, names, strict=True)), strict=True
    )
    if not root.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Private output only")
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": [digest(p / "all/done.json") for p in sources],
            "helpers": signature(
                (
                    *names,
                    "draw_port_stream",
                    "direct_gather_mode",
                    "compare_vertex_transfer",
                    "free_boundary_lengths",
                    "score_stitch_program",
                    "solve_local_seam_graph",
                    "train_signed_feed",
                )
            ),
            "modules": meta[1]["modules"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "check_modal_shortening")[1]
    rows = []
    saved = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        args = [checked(p, f, i) for p, f in zip(sources, ff, strict=True)]
        if (
            args[2]["input"] != [sig[5], sig[1], sig[3]]
            or args[1]["input"][0] != sig[0]
            or args[1]["input"][2] != sig[4]
        ):
            raise ValueError("Input drift")
        row = {"source": h, "rank": i, "input": sig, "events": test_rows(*args)}
        if old and i <= 8 and row != checked(out, old, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.extend(row["events"])
    table = []
    for tag, g in (("all", rows), ("harmed", [r for r in rows if r["harm"]])):
        if g:
            table.append(
                dict(
                    support="all",
                    metric=tag,
                    n=len(g),
                    **{k: sum(r[k] for r in g) for k in g[0] if k != "position"},
                )
            )
    finish(
        out,
        "first" if first else "all",
        saved,
        {"counts.csv": table} if table else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("vec", "base", "probe", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
