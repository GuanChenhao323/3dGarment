"""Measure training-number coverage and replay reference residuals on blocked seams."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from fit_program_numbers import PLAN, addresses, load
from grade_program_numbers import NUM, PREVIOUS
from grade_program_peers import LOOK, requests
from paired_controls import references
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from seam_reach import bound
from seam_reach import locked as pins
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact

GRADE = "a836e08d255046fd20a3ba4adf20592558830def25094d19f6fd647be79151fd"
FIT = "56fe426b52ce14cfaf01721aee5cdf1b5516468093a5800a90bbe425bbd92516"
LEVELS = ("exact", "named", "kind")


def first_hit(item, options, request):
    t, d, v, l = request
    op = item["op"]
    if op[:2] != [t, d]:
        raise ValueError("Changed donor")
    for i, (x, n) in enumerate(options, 1):
        if agreement(t, v, l, [*op[:3], x], tuple(d))["three"]:
            return i
    return 0


def blocked(p, gt, terms, stitch, link, req, pinned):
    x, y = link["gt"]
    a, b = stitch[:2]
    kind, donor, value, _ = terms[pair(x, y)]
    if tuple(y) == donor:
        a, b = b, a
        x, y = y, x
    raw = [kind, a, b]
    ref = [kind, x, y]
    if kind != "seam_equal":
        raw.append(value)
        ref.append(value)
        if req[:3] != [kind, a, value]:
            raise ValueError("Different transfer")
    lower = [bound(p, raw, pinned, budget=v) for v in (10, 20, 40)]
    if lower[0] <= 3.000001 or residual(p, raw) <= 3:
        raise ValueError("Different bound")
    delta = p.edge(tuple(a)).length() - p.edge(tuple(b)).length()
    if kind == "gather":
        delta = p.edge(tuple(a)).length() / value - p.edge(tuple(b)).length()
    return {
        "kind": kind,
        "address_changed": int(pair(a, b) != pair(x, y)),
        "ref_failed": int(residual(gt, ref) > 3),
        "short": int(kind != "seam_equal" and delta < 0),
        "long": int(kind != "seam_equal" and delta > 0),
        "blocked20": int(lower[1] > 3.000001),
        "blocked40": int(lower[2] > 3.000001),
    }


def audit(text, case, src, results, old, table, target):
    p, ops, _ = parse_output(text, "program")
    obj = json.loads(text)
    gt, graph = reference(target)
    labels = expected(gt, graph)
    links = old["proof"]["program"]["initial"]
    req = requests(obj["stitches"], links, labels)
    if req != results["requests"]:
        raise ValueError("Different reference")
    offers = {k: keys for k, x, keys in addresses(obj, ops)}
    entries = {v["key"]: v for v in case["info"]["parts"]}
    checks = []
    nums = []
    pinned = pins(p)
    for s, l in zip(obj["stitches"], links, strict=True):
        k = compact(pair(*s[:2]))
        entry = entries[k]
        if entry["blocked"]:
            checks.append(blocked(p, gt, labels, s, l, req[k], pinned))
        if k in offers:
            ranks = {
                m: first_hit(src["options"][k], table.get(key, []), req[k])
                for m, key in offers[k].items()
            }
            nums.append(
                {
                    "key": k,
                    "kind": entry["kind"],
                    "local": entry["hits"]["local"],
                    "own": entry["hits"]["own"],
                    "ranks": ranks,
                }
            )
    if bool(checks) != (case["info"]["status"] == "blocked"):
        raise ValueError("Different exclusion")
    return {"tags": case["tags"], "nums": nums, "checks": checks}


def coverage(v, m, n):
    j = v["ranks"][m]
    return bool(v["local"] or j > 0 and (n == 0 or j <= n))


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Different cohort")
    out = []
    reach = []
    for tag, n in (("roles", 96), ("miss", 29), ("solved", 10), ("unreachable", 14)):
        g = [r for r in rows if tag in r["tags"]]
        if len(g) != n:
            raise ValueError("Changed subset")
        for m in LEVELS:
            d = {"support": tag, "level": m, "n": n}
            for h, label in ((1, "mode"), (5, "five"), (0, "any")):
                d[label] = sum(all(coverage(v, m, h) for v in r["nums"]) for r in g)
                for kind in ("ease", "gather"):
                    d[label + "_" + kind] = sum(
                        coverage(v, m, h)
                        for r in g
                        for v in r["nums"]
                        if v["kind"] == kind
                    )
            out.append(d)
        if tag not in ("roles", "miss"):
            continue
        for kind in ("all", "ease", "gather", "seam_equal"):
            groups = [[v for v in r["checks"] if kind in ("all", v["kind"])] for r in g]
            items = [v for group in groups for v in group]
            z = {
                "support": tag,
                "kind": kind,
                "designs": sum(bool(group) for group in groups),
                "seams": len(items),
            }
            for k in (
                "address_changed",
                "ref_failed",
                "short",
                "long",
                "blocked20",
                "blocked40",
            ):
                z[k] = sum(v[k] for v in items)
                z[k + "_designs"] = sum(any(v[k] for v in group) for group in groups)
            z["clean_same_designs"] = sum(
                any(not (v["address_changed"] or v["ref_failed"]) for v in group)
                for group in groups
            )
            reach.append(z)
    return {"program_training_numbers.csv": out, "program_blocked_seams.csv": reach}


def run(val, refs, lookup, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    base = root / "numbers"
    src = [
        (base / "grade", "grade_program_numbers", GRADE),
        (base, "program_number_sources", NUM),
        (root / "grade", "grade_program_peers", PREVIOUS),
        (lookup, "grade_stitch_addresses", LOOK),
    ]
    idx = [inputs(p, "all", name) for p, name, h in src]
    if not (
        all(digest(p / "all/done.json") == h for p, name, h in src)
        and digest(root / "number_fit/all/done.json") == FIT
        and digest(refs) == idx[2][0]["refs"]
    ):
        raise ValueError("Changed source")
    table = load(val.parent / "paired", root)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "fit": FIT,
        "sources": [h for p, name, h in src],
        "helpers": {
            **idx[0][0]["helpers"],
            **signature(
                (
                    "fit_program_numbers",
                    "grade_program_numbers",
                    "paired_controls",
                    "grade_program_peers",
                    "score_stitch_program",
                )
            ),
        },
    }
    out = root / "number_fit/grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed result")
        print("Verified training inventory coverage")
        return
    cases, texts, _ = answers(val.parent / "paired", val, False)
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        row = checked(base / "grade", idx[0][1], i)
        if row["input"][:2] != sig[1:3]:
            raise ValueError("Different row")
        if not row["info"]:
            return {"input": sig, "tags": row["tags"]}
        pred, prev, old = [
            checked(p, f, i)
            for (p, k, h), (meta, f) in zip(src[1:], idx[1:], strict=True)
        ]
        if prev["input"][1] != sig[-1]:
            raise ValueError("Changed address")
        z = audit(
            texts["program"][i - 1],
            row,
            pred,
            prev,
            old,
            table,
            targets[cases[i - 1]["garment_id"]],
        )
        return {"input": sig, **z}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
