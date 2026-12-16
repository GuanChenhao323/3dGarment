"""Partition paired changes by the independent reference and the frozen donor."""

import argparse
from pathlib import Path

from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from draw_shortening_decision import POLICIES
from predict_stitch_program import digest, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import expand

TYPES = ("plain", "ease", "missed", "reversed", "modal", "other")


def group(o, p):
    if o[0] == "seam_equal":
        return "plain"
    if o[0] == "ease":
        return "ease"
    if p[0] != "gather":
        return "missed"
    if p[1] != o[1]:
        return "reversed"
    return "modal" if abs(o[3] - 1.1) <= 1e-6 else "other"


def transitions(refs, d, g):
    if not refs:
        return []
    base = d["entries"]["median"]
    ops = expand(base["drawing"]["geometry"], base["rules"])
    changes = []
    for k in POLICIES[1:]:
        a, b = (g["results"][z] for z in ("median", k))
        rules = d["entries"][d["owners"][k]]["rules"]
        for i, (o, x, y) in enumerate(
            zip(
                refs,
                a["audit"]["final"]["ref"],
                b["audit"]["final"]["ref"],
                strict=True,
            )
        ):
            j = a["details"][i]["index"]
            if j != b["details"][i]["index"] or {tuple(t) for t in o[1:3]} != {
                tuple(t) for t in ops[j][1:3]
            }:
                raise ValueError("Changed seam assignment")
            t = group(o, ops[j])
            changes.append(
                {
                    "method": k,
                    "metric": t,
                    "position": i,
                    "changed": int(base["rules"][j] != rules[j]),
                    "before": x,
                    "after": y,
                    "fix": int(x > y),
                    "harm": int(y > x),
                }
            )
    return changes


def tables(rows):
    scores = []
    for tag in ("all", "complete", "unseen"):
        items = [x for r in rows if tag == "all" or r[tag] for x in r["changes"]]
        for k in POLICIES[1:]:
            for t in TYPES:
                c = [x for x in items if x["method"] == k and x["metric"] == t]
                fields = ("changed", "before", "after", "fix", "harm")
                scores.append(
                    dict(
                        support=tag,
                        method=k,
                        metric=t,
                        n=len(c),
                        **{f: sum(x[f] for x in c) for f in fields},
                    )
                )
    return {"changes.csv": scores}


def run(base, root, first):
    out = root / "transitions"
    sources = (base, root / "decision", root / "decision_grade")
    names = (
        "grade_panel_vectors",
        "draw_shortening_decision",
        "grade_shortening_decision",
    )
    meta, ff = zip(
        *(inputs(p, "all", s) for p, s in zip(sources, names, strict=True)), strict=True
    )
    if (
        meta[2]["inputs"][0] != digest(sources[1] / "protocol.json")
        or meta[2]["inputs"][2] != digest(base / "protocol.json")
        or not root.resolve().is_relative_to(Path.home().resolve())
    ):
        raise ValueError("Wrong grades")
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
                )
            ),
            "modules": meta[2]["modules"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "trace_shortening_changes")[1]
    rows = []
    saved = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        sig = [f[name] for f in ff]
        b, d, g = [checked(p, f, i) for p, f in zip(sources, ff, strict=True)]
        if g["input"][0] != sig[1] or g["input"][2] != sig[0]:
            raise ValueError("Wrong scores")
        anchor = b["proof"]["late"]["initial"]
        z = transitions(anchor["ops"] if anchor else [], d, g)
        row = {
            "source": h,
            "rank": i,
            "input": sig,
            "complete": g["complete"],
            "unseen": g["unseen"],
            "changes": z,
        }
        if old and i <= 8 and checked(out, old, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
