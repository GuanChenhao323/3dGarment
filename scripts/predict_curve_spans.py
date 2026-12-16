"""Freeze equal-budget split predictions using only generated geometry and training edits."""

import argparse
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from curve_span_search import materialize, solve
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_jacket_headers import streams
from jacket_edge_roles import gaps
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import decoded

from sewable.core.pattern import Pattern


def training(d):
    m, _ = inputs(d / "rewire", "all", "learn_jacket_pairs")
    src = d / "surgery"
    if m["surgery"] != digest(src / "all/done.json") or m["decoded"] != digest(
        d / "decoded.json"
    ):
        raise ValueError("Changed training source")
    _, files = inputs(src, "all", "measure_panel_surgery")
    shapes = Counter()
    for j in range(1, 656):
        r = checked(src, files, j)
        for x in r["trials"]:
            if r["clean"] and x["state"] == "ok" and x["directed"]:
                p = Pattern.from_json(x["drawing"])
                degree = Counter(a[0] for s in p.stitches for a in (s.a, s.b))
                h = degree.most_common(1)[0][0]
                if p.panels[h].bbox()[0] != max(v.bbox()[0] for v in p.panels.values()):
                    raise ValueError("Unexpected hub")
                shapes[gaps(decoded(p))] += 1
    if list(shapes.values()) != [191]:
        raise ValueError("Unverified training prior")
    return m["models"]["edited"], next(iter(shapes))


def run(root, first):
    d = folder(root)
    cases, data = streams(root)
    model, prior = training(d)
    out = d / "spans"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "decoded": digest(d / "decoded.json"),
            "fit": digest(d / "rewire/protocol.json"),
            "plan": digest(Path("docs/curve-spans.md")),
            "helpers": signature(
                (
                    "curve_span_search",
                    "learn_jacket_pairs",
                    "grade_jacket_headers",
                    "jacket_edge_roles",
                    "score_stitch_program",
                    "decode_jacket_headers",
                    "stitch_topology",
                    "measure_panel_surgery",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in ("core/pattern", "core/geometry")
            },
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "predict_curve_spans")[1]
    saved = {}
    for j, c in enumerate(cases[: 2 if first else 16], 1):
        results = {}
        for arm in ARMS:
            p, _, _ = parse_output(data[j - 1][arm + "_both"]["text"], arm)
            variants = solve(p, model)
            for r in variants.values():
                q, _ = materialize(p, r)
                if gaps(decoded(q)) != prior:
                    raise ValueError("Topology drift")
            results[arm] = variants
        name = f"case_{j:03d}.json"
        row = {"rank": j, "external": c["rank"], "source": h, "results": results}
        if old and j <= 2 and checked(out, old, j) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
    finish(out, "first" if first else "all", saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
