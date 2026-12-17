"""Independently check new allocations, recording exact reuses for the later join."""

import argparse
import json
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_cone import (
    as_trace,
    cohort,
    contour_key,
    displacement,
    expected,
    failures,
    geometry,
    initial,
    mapping_of,
    parse_output,
    program,
    reference,
    structure,
)
from grade_supported_ease import DRAW, NEW, OUTPUT, validate
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

PILOT_HASH = "efd56789bc31ef241b5969dd9b042cf53097fcb1908139038119a43bbe55818a"
SCREEN = "e2d24919a228c21688258d26dda6b515209b2e74d059cee94138ed03691690d7"
BASE = ("early", "no_ease")
SOURCES = {
    "supported_ease": "draw_supported_ease",
    "typed_construction": "draw_typed_construction",
    "draw": "draw_conditional_links",
    "topology": "grade_conditional_links",
    "supported_grade": "grade_supported_ease",
}


def owners(items):
    known = {}
    result = {}
    for k in (*BASE, *NEW):
        v = items[k]
        key = compact([v[q] for q in ("drawing", "rules", "solution")])
        result[k] = known.setdefault(key, k)
    return result


def assess(item, b, top, ref):
    block = b["drawings"][b["owners"]["joint"]]
    free = parse_output(compact(block["free"]["drawing"]["geometry"]), "geometry")[0]
    exact = top["results"]["joint"]["exact"]
    d = item["drawing"]
    obj = d["geometry"]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    if int(contour_key(*structure(obj)) == target) != exact:
        raise ValueError("Topology")
    truth = reference(ref)
    base, tr, p = initial(d, *truth, None)
    trace = as_trace(tr)
    ctx = mapping_of(p, ref, trace)
    z, q, detail = geometry(p, ctx, trace, base, failures(p), item["solution"], exact)
    rules = expand(obj, item["rules"])
    score = program(q, z, rules, expected(*truth), obj["stitches"], trace, exact)
    score["pre_um"] = round(displacement(free, p) * 1000)
    score["end_um"] = round(displacement(free, q) * 1000) if q is not None else 0
    if (
        score["peak_um"] > 10000
        or score["joint"] != score["verified"] * score["self_pass"] * score["full_rule"]
    ):
        raise ValueError("Inconsistent score")
    return {"score": score, "proof": {"initial": tr, "final": detail}}


def check_pilot(items, b, top, ref, old):
    cache = {}
    for k in BASE:
        z = owners(items)[k]
        if z not in cache:
            cache[z] = assess(items[z], b, top, ref)
        if cache[z]["score"] != old["scores"][k] or compact(
            cache[z]["proof"]
        ) != compact(old["proof"][k]):
            raise ValueError("Pilot score drift")


def run(root, paired, refs, first):
    private(root)
    src = {k: inputs(root / k, "all", name) for k, name in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    g = root / "typed_construction_grade"
    pilot, idx = inputs(g, "first", "grade_typed_construction")
    if not (
        digest(g / "first/done.json") == PILOT_HASH
        and hashes["supported_grade"] == SCREEN
        and hashes["supported_ease"] == DRAW
        and hashes["typed_construction"] == OUTPUT
        and src["supported_ease"][0]["paired"] == digest(paired / "paired.json")
        and src["topology"][0]["refs"] == digest(refs)
        and all(
            pilot["sources"][k] == hashes[k]
            for k in ("typed_construction", "draw", "topology")
        )
    ):
        raise ValueError("Changed comparison")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **pilot["helpers"],
            **src["supported_grade"][0]["helpers"],
            **signature((*SOURCES.values(), "grade_typed_construction")),
        },
        "sources": hashes,
        "pilot": PILOT_HASH,
        "plan": digest(Path("docs/supported-rematch.md")),
    }
    rows = []
    truth = cohort(paired, refs)
    count = 0
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        s, p, b, top, screen = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            s["input"]["draw"] == p["input"]["draw"] == sig["draw"]
            and s["input"]["plans"] == top["input"][0] == b["input"]
            and all(
                screen["input"][k] == sig[k]
                for k in ("supported_ease", "typed_construction")
            )
        ):
            raise ValueError("Wrong design")
        items = validate(s, p)
        owner = owners(items)
        ref = truth[i - 1]
        if first:
            old = checked(g, idx, i)
            if any(
                old["input"][k] != sig[k]
                for k in ("typed_construction", "draw", "topology")
            ):
                raise ValueError("Wrong pilot")
            check_pilot(items, b, top, ref, old)
        fresh = {k: assess(items[k], b, top, ref) for k in NEW if owner[k] == k}
        if len(fresh) != s["computed"]:
            raise ValueError("Wrong reuse")
        count += len(fresh)
        rows.append({"rank": i, "input": sig, "owners": owner, "fresh": fresh})
        if i % 50 == 0:
            print("independent", i, count, flush=True)
    if count != (7 if first else 210):
        raise ValueError("Changed denominator")
    seal(root / "supported_rematch", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
