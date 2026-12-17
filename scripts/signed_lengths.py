"""Compare reachable lengths and prediction errors on complete signed contour maps."""

import argparse
import hashlib
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_redraw import BASE
from guard_cut_geometry import failures
from marginal_draw import seal
from match_witness import components
from minimum_seam_radius import individual
from ordered_maps import bounds
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from screen_panel_edits import accepts, lengths
from seam_fragments import signature
from seam_reach import floor_error
from stitch_topology import contour_key, structure

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact, expand

FILES = {
    "contour_dimensions": "contour_dimensions",
    "draw": "draw_conditional_links",
    "typed_construction": "draw_typed_construction",
    "typed_construction_grade": "grade_typed_construction",
    "topology": "grade_conditional_links",
}
ARMS = ("free", "equal_start", "early", "mode")
FIELDS = (
    "seam_equal",
    "ease",
    "gather",
    "endpoint",
    "initial",
    "family",
    "direction",
    "program",
    "finish",
    "common",
)
GROUPS = {"exact": 177, "miss": 49, "other": 128, "panel": 45}
DIM = "9cd8983f305d2ab8f6d1e2df643e5a08c7aef2df12023c30a9b317f38300084f"


def signed(left, right):
    a, b = components(left), components(right)
    if {k: len(v) for k, v in a.items()} != {k: len(v) for k, v in b.items()}:
        raise ValueError("Changed signed contour")
    return [
        [
            [[dict(zip(s[0], t, strict=True)) for t in targets] for targets in b[k]]
            for s in a[k]
        ]
        for k in sorted(a)
    ]


def compare(mapping, ops, truth, before, intervals, after):
    passes = dict.fromkeys(FIELDS, True)
    for op in ops:
        a, b = map(tuple, op[1:3])
        if a not in mapping:
            if b in mapping:
                raise ValueError("Disconnected partners")
            continue
        kind, donor, val, recv = truth[pair(mapping[a], mapping[b])]
        if mapping[b] == donor:
            a, b = b, a
        if mapping[a] != donor:
            raise ValueError("Missing donor")
        v = agreement(kind, val, recv, op, a)
        passes["family"] &= bool(v.get("kind"))
        passes["direction"] &= bool(v.get("side"))
        passes["program"] &= bool(v.get("three"))
        passes[kind] &= (
            floor_error([kind, a, b, val], intervals[a], intervals[b]) <= 3.000001
        )
        passes["initial"] &= seam_line_residual(kind, before[a], before[b], val) <= 3
        passes["finish"] &= seam_line_residual(kind, after[a], after[b], val) <= 3
    passes["endpoint"] = all(passes[k] for k in FIELDS[:3])
    passes["common"] = passes["program"] and passes["finish"]
    return [passes[k] for k in FIELDS]


def replay(item, grade, source, blocks, truth):
    obj = item["drawing"]["geometry"]
    if structure(obj) != source:
        raise ValueError("Addresses changed")
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, item["rules"])
    addr = {u for a, b, _ in source[1] for u in (a, b)}
    if {pair(tuple(op[1]), tuple(op[2])) for op in ops} != {
        pair(a, b) for a, b, _ in source[1]
    } or len(ops) != len(truth):
        raise ValueError("Requests incomplete")
    q = restore(p, **item["solution"]["step"]) if grade else p
    before = lengths(p, addr)
    after = lengths(q, addr)
    intervals = {k: individual(p.edge(k), 10.0)[0] for k in addr}
    clean = int(not failures(q))
    own = int(accepts(ops, after))
    if grade and (
        not grade["valid"] or clean + grade["t1_fail"] != 1 or own != grade["self_pass"]
    ):
        raise ValueError("Replay drift")
    results = bounds(blocks, lambda m: compare(m, ops, truth, before, intervals, after))
    z = {}
    for k, (anymap, allmaps) in zip(FIELDS, results, strict=True):
        z[k] = anymap
        z[k + "_all"] = allmaps
        if allmaps > anymap:
            raise ValueError("Unattainable")
    if not (
        z["common"] <= z["finish"] <= z["endpoint"]
        and z["common"] <= z["program"] <= z["direction"] <= z["family"]
        and z["initial"] <= z["endpoint"]
    ):
        raise ValueError("Inconsistent bounds")
    return {
        **z,
        "clean": clean,
        "self_pass": own,
        "common_clean_self": z["common"] * clean * own,
        "official_verified": grade["verified"] if grade else 0,
        "official_joint": grade["joint"] if grade else 0,
    }


def evaluate(draw, plans, graded, ref):
    free = draw["drawings"][draw["owners"]["joint"]]["free"]["drawing"]
    source = structure(free["geometry"])
    target = structure(json.loads(ref["geometry_text"]))
    parts = signed(source, target)
    truth = expected(*reference(ref))
    items = {k: plans["entries"][plans["owners"][k]] for k in ARMS[1:]}
    items["free"] = {"drawing": free, "rules": items["early"]["rules"]}
    z = {
        k: replay(
            items[k], graded["scores"][k] if k != "free" else None, source, parts, truth
        )
        for k in ARMS
    }
    if any(
        z[k][f] != z["early"][f]
        for k in ("free", "equal_start")
        for f in ("family", "direction", "program", "program_all")
    ):
        raise ValueError("Changed program")
    return z


def decision(n, z):
    losses = {
        "family": n - z["family"],
        "direction": z["family"] - z["direction"],
        "amount": z["direction"] - z["program"],
    }
    shape = z["program"] - z["common"]
    next_step = (
        max(losses, key=losses.get)
        if n - z["program"] >= 25
        else "geometry"
        if shape >= 10
        else "rematch"
    )
    return {**losses, "geometry": shape, "common": z["common"], "next": next_step}


def tables(rows):
    scores = []
    pairs = []
    for tag, n in GROUPS.items():
        g = [r["scores"] for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Lost exact cases")
        for k in ARMS:
            z = {f: sum(a[k][f] for a in g) for f in g[0][k]}
            if k == "free":
                z["official_verified"] = z["official_joint"] = "na"
            scores.append({"support": tag, "arm": k, "n": n, **z})
            if k != "early":
                for field in ("endpoint", "initial", "finish", "program", "common"):
                    delta = [a["early"][field] - a[k][field] for a in g]
                    pairs.append(
                        {
                            "support": tag,
                            "against": k,
                            "metric": field,
                            "gain": delta.count(1),
                            "loss": delta.count(-1),
                        }
                    )
    v = next(r for r in scores if r["support"] == "miss" and r["arm"] == "early")
    return {
        "signed_lengths.csv": scores,
        "signed_pairs.csv": pairs,
        "signed_decision.csv": [decision(v["n"], v)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    grades = src["typed_construction_grade"][0]
    if not (
        h["contour_dimensions"] == DIM
        and h["typed_construction_grade"] == BASE
        and src["topology"][0]["refs"] == digest(refs)
        and src["typed_construction"][0]["paired"] == digest(paired / "paired.json")
        and all(
            grades["sources"][k] == h[k]
            for k in ("draw", "typed_construction", "topology")
        )
    ):
        raise ValueError("Unmatched archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/signed-lengths.md")),
        "helpers": {
            **src["contour_dimensions"][0]["helpers"],
            **grades["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "ordered_maps",
                    "guard_cut_geometry",
                    "match_witness",
                    "minimum_seam_radius",
                    "score_rule_recovery",
                    "screen_panel_edits",
                    "seam_reach",
                    "compare_visible_repairs",
                    "free_boundary_lengths",
                )
            ),
        },
        "seamline": digest(Path("sewable/check/seamline.py")),
    }
    out = root / "signed_lengths"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Changed summaries")
        print("Verified signed lengths")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        d, b, p, g, t = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            d["input"]["draw"]
            == sig["draw"]
            == g["input"]["draw"]
            == p["input"]["draw"]
            and g["input"]["typed_construction"] == sig["typed_construction"]
            and g["input"]["topology"] == sig["topology"]
            and g["exact"]
            == hashlib.sha256(
                repr(
                    contour_key(*structure(json.loads(truth[i - 1]["geometry_text"])))
                ).encode()
            ).hexdigest()
            and ("exact" in d["tags"]) == bool(t["results"]["joint"]["exact"])
        ):
            raise ValueError("Wrong design")
        r = {"rank": i, "input": sig, "tags": d["tags"]}
        if "exact" in d["tags"]:
            r["scores"] = evaluate(b, p, g, truth[i - 1])
            if r["scores"]["free"]["endpoint"] > d["metrics"]["escape"]:
                raise ValueError("Relaxation excluded a signed witness")
        rows.append(r)
        if i % 50 == 0:
            print("checked", i, flush=True)
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["signed_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
