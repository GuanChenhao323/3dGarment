"""Check per-seam selection and interpolation bounds with rational witnesses."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from grade_contour_amounts import LOCK
from paired_program_peers import DEVELOPMENT, DRAW, archive, locked, operations
from predict_stitch_program import digest
from program_peer_tables import conflict, radius
from project_stitch_addresses import answers
from read_paired_amounts import proposals
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact

SUPPORT = "8f99351a88e51c24de3c3d41920ad1cbf0941341094a680504f0877b5fde2a50"
PROTOCOL = Path("docs/amount-hull.md")
CODES = "EMFC"
MASKS = tuple("".join(s) for n in range(1, 5) for s in combinations(CODES, n))


def evaluate_range(values, req):
    t = Fraction(req[2])
    delta = radius(req)
    lo, hi = min(values), max(values)
    select = any(abs(x - t) <= delta for x in values)
    if hi < t - delta:
        return False, False, "higher", None
    if lo > t + delta:
        return False, False, "lower", None
    value = max(lo, min(hi, t))
    weight = (value - lo) / (hi - lo) if hi > lo else Fraction(0)
    restored = lo * (1 - weight) + hi * weight
    if not (
        0 <= weight <= 1
        and value == restored
        and abs(restored - t) * Fraction(req[3]) <= 3 * (t + int(req[0] == "ease"))
    ):
        raise ValueError("Invalid witness")
    return select, True, "inside", str(weight)


def bound(req, sources):
    result = {mask: [1, 1] for mask in MASKS}
    sites = {}
    for ops in zip(*(sources[k] for k in CODES), strict=True):
        kind, a, b = ops[0][:3]
        loc = compact(pair(a, b))
        target = req[loc]
        if any(op[:3] != ops[0][:3] for op in ops) or kind != target[0]:
            raise ValueError("Changed roles")
        if kind == "seam_equal":
            continue
        if tuple(target[1]) != tuple(a) or loc in sites:
            raise ValueError("Different donor")
        values = {k: Fraction(op[3]) for k, op in zip(CODES, ops, strict=True)}
        for mask in MASKS:
            single, hull, label, w = evaluate_range([values[k] for k in mask], target)
            result[mask][0] *= int(single)
            result[mask][1] *= int(hull)
            if mask == CODES:
                sites[loc] = [kind, label, w]
    if len(sources["E"]) != len(req) or len(sites) != sum(
        x[0] != "seam_equal" for x in req.values()
    ):
        raise ValueError("Different addresses")
    return result, sites


def tables(rows):
    keep = [r for r in rows if r["result"]]
    groups = defaultdict(list)
    for r in keep:
        groups[r["key"]].append(r)
    pairs = []
    for group in groups.values():
        for a, b in combinations(group, 2):
            if any(conflict(req, b["requests"][k]) for k, req in a["requests"].items()):
                pairs.append((a, b))
    used = {r["rank"] for p in pairs for r in p}
    if (len(rows), len(keep), len(pairs), len(used)) != (500, 96, 41, 29):
        raise ValueError("Wrong population")
    scores = []
    for mask in MASKS:
        for i, label in enumerate(("select", "hull")):
            passes = {r["rank"] for r in keep if r["result"][mask][i]}
            ok = [p for p in pairs if all(r["rank"] in passes for r in p)]
            scores.append(
                {
                    "sources": mask,
                    "choice": label,
                    "n": len(rows),
                    "eligible": len(keep),
                    "full": len(passes),
                    "subset": len(passes & used),
                    "pairs": len(ok),
                    "designs": len({r["rank"] for p in ok for r in p}),
                }
            )
    failures = []
    for tag, g in (
        ("eligible", keep),
        ("in_pairs", [r for r in keep if r["rank"] in used]),
    ):
        errors = Counter((k, label) for r in g for k, label, _ in r["sites"].values())
        for kind in ("gather", "ease"):
            failures.append(
                dict(
                    subset=tag,
                    n=len(g),
                    kind=kind,
                    **{
                        reason: errors[kind, reason]
                        for reason in ("inside", "higher", "lower")
                    },
                )
            )
    return {"carc_hull.csv": scores, "carc_range.csv": failures}


def run(val, draw, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    support = root / "support"
    plans = root / "plans"
    _, sf = inputs(support, "all", "audit_contour_support")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    _, idx = inputs(plans, "all", "project_contour_amounts")
    if (
        digest(support / "all/done.json") != SUPPORT
        or digest(draw / "all/done.json") != DRAW
        or digest(plans / "all/done.json") != LOCK
    ):
        raise ValueError("Different archive")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PROTOCOL),
        "helpers": signature(
            (
                "read_paired_amounts",
                "score_stitch_program",
                "paired_program_peers",
                "program_peer_tables",
                "project_stitch_addresses",
                "audit_contour_support",
                "grade_contour_amounts",
            )
        ),
        "support": SUPPORT,
        "draw": DRAW,
        "predictions": LOCK,
    }
    out = root / "hull"
    if published:
        meta, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if meta != stamp or any(
            render(v) != path.read_bytes()
            for k, v in tables(rows).items()
            for path in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different table")
        print("Hull tables verified")
        return
    cases, texts, _ = answers(val.parent / "paired", val, False)

    def evaluate(i, name):
        d = checked(draw, df, i)
        pred = checked(plans, idx, i)
        old = checked(support, sf, i)
        if (
            d["design"] != cases[i - 1]["design_id"]
            or pred["key"] != old["key"]
            or pred["input"] != df[name]
            or old["input"][-1] != idx[name]
        ):
            raise ValueError("Wrong source")
        result = {}
        sites = {}
        req = old["requests"]
        if old["flags"].get("emitted", {}).get("role"):
            item = d["drawings"]["program"]
            p = parse_output(texts["program"][i - 1], "program")[0]
            raw = operations(item, "emitted")
            methods = {"E": raw, "M": proposals(p, raw)["typed"]}
            for k, m in (("F", "frequency"), ("C", "contour")):
                owner = pred["owners"]["emitted_" + m]
                methods[k] = (
                    pred["solutions"][owner]["operations"]
                    if owner in pred["solutions"]
                    else operations(item, owner)
                )
            result, sites = bound(req, methods)
            for k, m in (("F", "frequency"), ("C", "contour")):
                if result[k][0] != old["flags"]["emitted"][m + "1"]:
                    raise ValueError("Different singleton")
        return {
            "input": [df[name], sf[name], idx[name]],
            "requests": req,
            "key": old["key"],
            "result": result,
            "sites": sites,
        }

    archive(out, stamp, first, evaluate, tables)
    part = "first" if first else "all"
    for p in sorted((out / part).glob("*.csv")):
        print(p.name, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "draw", "root"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
