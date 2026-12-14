"""Measure coverage on two fixed address systems and decompose actual signed errors."""

import argparse
import json
from pathlib import Path

from audit_contour_orbits import programs
from compare_visible_repairs import pair
from cover_amount_windows import DELTA
from direct_gather_mode import finish
from draw_amount_quantiles import LISTS
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_amount_quantiles import BASE, check_menu, pinned
from grade_contact_tables import kind
from intervene_contact_amount import pattern
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure
from train_signed_feed import LOW, K

GRID = [min(3.0, max(1.1, 1 / (1 - LOW - i * DELTA))) for i in range(K)]
METHODS = ("median", "window1", "quantiles", "window5", "grid")
CATEGORIES = ("wrong_role", "hit", "cancel", "amount", "solver", "both", "sum")


def invariant(e, b, ref, truth):
    d = e["drafts"][e["owners"][BASE]]["geometry"]
    idx = {pair(a, b): j for j, (a, b, _) in enumerate(d["stitches"])}
    gt, graph = truth
    _, _, addresses, ops = programs(
        structure(d), structure(json.loads(ref["geometry_text"])), graph
    )
    result = []
    for op in b["ops"]:
        if kind(op) != "other_gather":
            continue
        key = pair(*op[1:3])
        j = idx[key]
        side = d["stitches"][j][:2].index(op[1])
        if len(ops[key]) != 1 or json.loads(json.dumps(next(iter(ops[key])))) != op:
            raise ValueError("Unexpected ambiguity")
        donors = []
        for ab in addresses[key]:
            r = graph.seam_relation_for_stitch(*ab)
            if r.type != "gather" or abs(r.args["r"] - op[3]) > 1e-9:
                raise ValueError("Different declaration")
            donors.append(gt.edge(tuple(r.args["a"])).length())
        result.append((j, side, op, max(donors)))
    return result


def classify(amount, solver):
    if abs(amount + solver) <= 3:
        return "hit" if max(abs(amount), abs(solver)) <= 3 else "cancel"
    if abs(amount) > 3:
        return "both" if abs(solver) > 3 else "amount"
    return "solver" if abs(solver) > 3 else "sum"


def decompose(q, op, side, c):
    d, r = [q.edge(tuple(k)).length() for k in op[1:3]]
    total = d / op[3] - r
    if abs(abs(total) - residual(q, op)) > 1e-8:
        raise ValueError("Inconsistent directed residual")
    if not c or c[1] != side:
        return {"category": "wrong_role", "passed": int(abs(total) <= 3)}
    delta = d / op[3] - d / c[2]
    err = d / c[2] - r
    cat = classify(delta, err)
    if (cat in ("hit", "cancel")) != (abs(total) <= 3):
        raise ValueError("Tolerance boundary")
    return {
        "category": cat,
        "passed": int(abs(total) <= 3),
        "amount": delta,
        "solver": err,
    }


def detail(item, u, w, solved):
    j, side, op, length = item
    m = u["rules"][BASE][j]
    z = w["proposals"][j]
    if bool(z) != bool(m) or (z and z["side"] != m[1]):
        raise ValueError("Different role")
    correct = bool(m) and m[1] == side
    raw = dict.fromkeys(METHODS, 0)
    if correct:
        menus = (
            [m[2]],
            z["windows"]["1"],
            [u["rules"][k][j][2] for k in LISTS["aligned"]],
            z["windows"]["5"],
            GRID,
        )
        raw = {
            k: int(any(length * abs(1 / p - 1 / op[3]) <= 3 for p in menu))
            for k, menu in zip(METHODS, menus, strict=True)
        }
    obs = {k: decompose(q, op, side, u["rules"][k][j]) for k, q in solved.items()}
    return {"stitch": j, "correct": int(correct), "raw": raw, "actual": obs}


def inspect(e, g, b, u, w, ref):
    if e["status"] != "ok":
        return {"pinned": [], "invariant": []}
    check_menu(e, u)
    truth = reference(ref)
    fixed = pinned(e, g, truth)
    special = (
        invariant(e, b, ref, truth)
        if b["signed"] and b["gathers"] == "other" and not b["ambiguous"]
        else []
    )
    if not fixed and not special:
        return {"pinned": [], "invariant": []}
    key = e["owners"][BASE]
    variants = {
        BASE: {"draft": e["drafts"][key], "step": e["steps"][key]},
        **u["entries"],
    }
    solved = {}
    cache = {}
    for k in LISTS["aligned"]:
        m = u["owners"][k]
        if m not in cache:
            v = variants[m]
            if v["step"]["status"] != "ok":
                raise ValueError("Inspect failure")
            cache[m] = restore(pattern(v["draft"]), **v["step"]["step"])
        solved[k] = cache[m]
    return {
        a: [detail(item, u, w, solved) for item in items]
        for a, items in (("pinned", fixed), ("invariant", special))
    }


def tables(rows):
    coverage = []
    decomposition = []
    for tag in ("pinned", "invariant"):
        sets = [r[tag] for r in rows if r[tag]]
        if not sets:
            continue
        seq = [v for z in sets for v in z]
        base = {
            "support": tag,
            "designs": len(sets),
            "seams": len(seq),
            "correct": sum(v["correct"] for v in seq),
        }
        for m in METHODS:
            control = "quantiles" if m in ("window5", "grid") else "median"
            coverage.append(
                dict(
                    **base,
                    method=m,
                    control=control,
                    hits=sum(v["raw"][m] for v in seq),
                    complete=sum(all(v["raw"][m] for v in z) for z in sets),
                    gain=sum(v["raw"][m] > v["raw"][control] for v in seq),
                    loss=sum(v["raw"][m] < v["raw"][control] for v in seq),
                )
            )
        for m in (*LISTS["aligned"], "any"):
            obs = [
                [v["actual"][m]] if m != "any" else list(v["actual"].values())
                for v in seq
            ]

            def counts(c, obs=obs):
                return sum(any(t["category"] == c for t in z) for z in obs)

            decomposition.append(
                dict(
                    **base,
                    method=m,
                    passed=sum(any(t["passed"] for t in z) for z in obs),
                    amount_in=sum(
                        any(abs(t.get("amount", 4)) <= 3 for t in z) for z in obs
                    ),
                    own_in=sum(
                        any(abs(t.get("solver", 4)) <= 3 for t in z) for z in obs
                    ),
                    **{c: counts(c) for c in CATEGORIES},
                )
            )
    return {"coverage.csv": coverage, "decomposition.csv": decomposition}


def run(paired, refs, draw, graded, pred, bounds, windows, out, first):
    roots = draw, graded, pred, bounds, windows
    meta = [read(d / "protocol.json") for d in roots]
    src = [read(d / "all/done.json") for d in roots]
    hashes = [digest(d / "all/done.json") for d in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or not meta[1]["source"] == meta[2]["source"] == hashes[0]
        or meta[3]["sources"][:2] != hashes[:2]
        or meta[4]["sources"] != hashes[:3:2]
        or meta[1]["refs"] != digest(refs)
        or meta[0]["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Cohort drift")
    for d, m, s in zip(roots, meta, src, strict=True):
        if m["helpers"] != signature(m["helpers"]) or s["source"] != digest(
            d / "protocol.json"
        ):
            raise ValueError("Stale inputs")
    cases = cohort(paired, refs)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "sources": hashes,
            "helpers": signature(
                (
                    "grade_amount_quantiles",
                    "audit_contour_orbits",
                    "cover_amount_windows",
                    "draw_amount_quantiles",
                    "draw_garment_modes",
                    "audit_role_amount",
                    "grade_contact_tables",
                    "free_boundary_lengths",
                    "repair_rectangular_panels",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Pilot drift")
    rows = []
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d, g, u, b, w = [
            checked(root, s["files"], i) for root, s in zip(roots, src, strict=True)
        ]
        if (
            not g["input"] == u["input"] == src[0]["files"][name]
            or w["inputs"] != [src[j]["files"][name] for j in (0, 2)]
            or b["design"] != g["design"]
            or g["design"] != cases[i - 1]["design_id"]
        ):
            raise ValueError("Unpaired inputs")
        if not first and i <= 120:
            row = checked(out, pilot["files"], i)
        else:
            row = {
                "rank": i,
                "design": g["design"],
                "source": stamp,
                **inspect(d["entry"], g, b, u, w, cases[i - 1]),
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "graded", "pred", "bounds", "windows", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
