"""Paired structural choices with and without Typed expansion, using frozen scores."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_graph_kernel import paths, select
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_live_address import cohorts
from score_panel_paths import measure
from seam_fragments import signature
from stitch_topology import structure


def evaluate(obj, pool, n, ranking, baseline):
    target = measure(structure(obj))
    scores = ranking["scores"]
    if (
        n != ranking["n"]
        or [s[0] for s in scores] != [p[0] for p in pool]
        or select(scores, n) != ranking["picks"]
    ):
        raise ValueError("Different score or choice")
    out = {}
    memo = {}
    for m, j in ranking["picks"].items():
        if j not in memo:
            a = measure(shape(pool[j][1]))
            memo[j] = {k: int(v == target[k]) for k, v in a.items()}
        out[m] = {**memo[j], "new_path": int(j >= n)}
    for m, k in (("native_old", "base"), ("native_expanded", "typed")):
        if any(out[m][j] != baseline["values"][k][j] for j in target):
            raise ValueError("Wrong baseline")
    return out


def report(rows, first):
    table = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m, fields in rows[0]["values"].items():
            arm, group = m.split("_")
            base = "native_" + group
            original = arm + "_old"
            totals = {k: sum(r["values"][m][k] for r in g) for k in fields}
            for control, prefix in ((base, ""), (original, "expand_")):
                for k in ("exact", "oriented"):
                    delta = [r["values"][m][k] - r["values"][control][k] for r in g]
                    totals[prefix + "gain_" + k] = delta.count(1)
                    totals[prefix + "loss_" + k] = delta.count(-1)
            table.append(
                {
                    "support": tag,
                    "n": len(g),
                    "method": m,
                    "changed": sum(r["picks"][m] != r["picks"][base] for r in g),
                    **totals,
                }
            )
    return {"choices.csv": table}


def run(paired, refs, guide, votes, draw, pred, rank, score, out, first):
    roots = [guide, votes, draw, pred, rank, score]
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_paths",
        "predict_graph_kernel",
        "score_panel_paths",
    )
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    _, pilot = inputs(rank, "first", "predict_graph_kernel")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or len(pilot) != 8
        or any(h[4][k] != v for k, v in pilot.items())
        or meta[4]["paired"] != digest(paired / "paired.json")
        or not meta[4]["inputs"]
        == meta[5]["inputs"][:4]
        == [digest(p / "all/done.json") for p in roots[:4]]
        or meta[5]["refs"] != digest(refs)
    ):
        raise ValueError("Different data")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **meta[5]["helpers"],
                **signature((*names, "score_live_address")),
            },
            "refs": digest(refs),
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        g, v, d, z, r, s = [checked(p, hh, i) for p, hh in zip(roots, h, strict=True)]
        hh = [l[f] for l in h]
        if not r["input"] == s["input"][:4] == hh[:4]:
            raise ValueError("Different cases")
        a = evaluate(json.loads(ref["geometry_text"]), *paths(g, v, d, z), r, s)
        row = {
            "rank": i,
            "source": stamp,
            "input": hh,
            "picks": r["picks"],
            "values": a,
            **{k: s[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append(row)
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "paired",
        "refs",
        "guide",
        "votes",
        "draw",
        "pred",
        "rank",
        "score",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
