"""Audit sealed partner proposals, checking coverage against the inventory."""

import argparse
from fractions import Fraction
from pathlib import Path

import networkx as nx
from check_plan_evidence import render
from check_slot_incidence import reference
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from partner_flags import ARMS, TYPES, agreement
from partner_inventory import build, named, simple
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from seam_fragments import signature


def diagnostics(votes, old, new):
    a, b = [agreement(votes, z["counts"], z["n"]) for z in (old, new)]
    scores = {}
    for j, k in enumerate((*TYPES, "flags")):
        x, y = (sum(a), sum(b)) if k == "flags" else (a[j], b[j])
        scores[k] = {"target": int(y > x), "original": int(y < x), "tie": int(y == x)}
        if k != "flags":
            p, q = [Fraction(z["counts"][j], z["n"]) for z in (old, new)]
            scores[k]["separated"] = int(2 * abs(p - q) >= 1)
    return scores


def canonical(edges):
    return tuple(map(tuple, edges))


def evaluate(p, r, target):
    names = tuple(p["names"])
    t = build(*target, False)
    base = canonical(p["choices"]["joint"])
    bins = {canonical(x["edges"]): x for x in p["bins"]}
    info = r["metrics"]
    if (
        len(bins) != info["adj_choices"]
        or sum(x["n"] for x in bins.values()) != info["support"]
    ):
        raise ValueError("Inventory mismatch")
    values = {}
    for k in ARMS:
        u = canonical(p["choices"][k])
        if u != base and not (u in bins and base in bins):
            raise ValueError("Unavailable proposal")
        g = build(names, [(a, b, 1) for a, b in u], False)
        values[k] = int(nx.is_isomorphic(g, t))
    if values["joint"] != info["adj_base"]:
        raise ValueError("Incorrect control")
    tags = [k for k in ("all", "unseen", "novel") if k in r["tags"]]
    details = {}
    if "focus" in r["tags"] and info["adj_named_both"]:
        want = simple(target[1])
        if names != target[0] or base == want:
            raise ValueError("Invalid comparison")
        tags.append("both")
        details = diagnostics(p["votes"], bins[base], bins[want])
    return {"tags": tags, "correct": values, "contrast": details}


def decision(d):
    return {
        "recovered": d["both", "flags"],
        "advance": int(
            d["both", "flags"] >= 10
            and d["all", "flags"]
            > max(d["all", k] for k in ("joint", "frequency", "shift"))
            and d["novel", "flags"] >= d["novel", "joint"]
        ),
    }


def tables(rows):
    results = []
    for tag, n, total in (
        ("all", 500, 340),
        ("both", 47, 0),
        ("novel", 42, 12),
        ("unseen", 111, 46),
    ):
        g = [r["correct"] for r in rows if tag in r["tags"]]
        if len(g) != n or sum(z["joint"] for z in g) != total:
            raise ValueError("Wrong stratum")
        for k in ARMS:
            results.append(
                {
                    "support": tag,
                    "arm": k,
                    "n": n,
                    "correct": sum(z[k] for z in g),
                    "gains": sum(z[k] > z["joint"] for z in g),
                    "losses": sum(z[k] < z["joint"] for z in g),
                }
            )
    contrasts = []
    for k in (*TYPES, "flags"):
        g = [r["contrast"][k] for r in rows if "both" in r["tags"]]
        contrasts.append(
            {
                "arm": k,
                "n": len(g),
                **{v: sum(z[v] for z in g) for v in ("target", "original", "tie")},
                "separated": sum(z["separated"] for z in g) if k != "flags" else "na",
            }
        )
    return {
        "flag_adjacency.csv": results,
        "flag_contrasts.csv": contrasts,
        "flag_decision.csv": [
            decision({(r["support"], r["arm"]): r["correct"] for r in results})
        ],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = root / "partner_flags"
    inv = root / "partner_inventory"
    pm, pf = inputs(src, "all", "partner_flags")
    im, rf = inputs(inv, "all", "partner_inventory")
    h = digest(src / "all/done.json")
    last = digest(inv / "all/done.json")
    if (
        h != "bb3623c50117f78545ca66aed6fea3fa29db7995ed2c8fb3884488c1d2e9532a"
        or last != "e4063d5ec9d7b93bd5987f1163dc9dfa26be98108c49e4b871c0cbac69448606"
        or pm["data"] != im["training"]
        or pm["plan"] != digest(Path("docs/partner-flags.md"))
    ):
        raise ValueError("Wrong inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source": h,
        "inventory": last,
        "plan": pm["plan"],
        "refs": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": {
            **im["helpers"],
            **pm["helpers"],
            **signature(("partner_inventory", "partner_flags")),
        },
    }
    out = root / "flag_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if old != stamp or any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in t.items()
        ):
            raise ValueError("Different results")
        print("Verified partner flags")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        p = checked(src, pf, i)
        r = checked(inv, rf, i)
        if p["input"] != r["input"]["presence_mass"]:
            raise ValueError("Different image")
        target = named(reference(truth[i - 1]["geometry_text"]))
        key = f"case_{i:03d}.json"
        rows.append({"rank": i, "input": [pf[key], rf[key]], **evaluate(p, r, target)})
    summary = {} if first else tables(rows)
    seal(out, stamp, rows, first, summary)
    if not first:
        print(render(summary["flag_decision.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
