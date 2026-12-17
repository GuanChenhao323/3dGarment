"""Post-hoc, reference-assisted rank coverage of entire sewing programs."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from seam_fragments import signature
from summarize_amount_selector import AUDIT, PROJECTION
from train_amount_selector import POLICIES

BUDGETS = (1, 2, 3, 5, 10, 15)


def depth(field, values, hits, choice):
    z = field["scores"]
    if not len(z) == len(hits) == len(values) <= 15 or not any(hits):
        raise ValueError("Unreachable address")
    order = sorted(
        range(len(z)), key=lambda i: (-z[i], abs(values[i] - values[choice]), values[i])
    )
    if order[0] != field["choice"]:
        raise ValueError("Argmax changed")
    return next(i for i, j in enumerate(order, 1) if hits[j])


def analyze(a, p, records):
    if a["rank"] != p["rank"] or set(p["detail"]) != {str(e["j"]) for e in a["events"]}:
        raise ValueError("Wrong case")
    available = a["available"]
    flags = {k: s["full_rule"] for k, s in a["summary"].items()}
    out = {
        "rank": a["rank"],
        "available": available,
        "blocked": a["blocked"],
        "missed": available - flags["median"],
        "whole": max(flags.values()),
        "mixed": available,
    }
    if not available:
        if out["whole"]:
            raise ValueError("Inconsistent ceiling")
        return {**out, "depths": {}}
    ranks = {k: 1 for k in POLICIES}
    for e in a["events"]:
        d = p["detail"][str(e["j"])]
        h = e["hits"]
        r = records[e["field"]]
        if d["field"] != e["field"] or not h or not any(h):
            raise ValueError("Impossible field")
        out["mixed"] *= int(any(h[t] for t in e["indices"].values()))
        for k in POLICIES:
            f = d["evidence"][k]
            if e["indices"][k] != f["choice"]:
                raise ValueError("Different selection")
            ranks[k] = max(ranks[k], depth(f, r["values"], h, r["middle"]))
    if out["mixed"] < out["whole"] or any(
        (v == 1) != flags[k] for k, v in ranks.items()
    ):
        raise ValueError("Lost top-one result")
    return {**out, "depths": ranks}


def tables(rows):
    data = []
    for tag in ("all", "available", "missed", "blocked"):
        sub = [r for r in rows if tag == "all" or r[tag]]
        for k in POLICIES:
            counts = {
                f"top{b}": sum(r["depths"].get(k, 16) <= b for r in sub)
                for b in BUDGETS
            }
            data.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(sub),
                    **{
                        t: sum(r[t] for r in sub)
                        for t in ("whole", "mixed", "available")
                    },
                    **counts,
                }
            )
    return {"number_ranks.csv": data}


def run(root, first, published):
    private(root)
    ap = root / "number_audit"
    pp = root / "number_projection"
    fit = root / "number_fit/all/done.json"
    m, ai = inputs(ap, "all", "audit_amount_selector")
    q, pi = inputs(pp, "all", "apply_amount_selector")
    if not (
        digest(ap / "all/done.json") == AUDIT
        and m["sources"]["number_projection"]
        == digest(pp / "all/done.json")
        == PROJECTION
        and q["fit"] == digest(fit)
    ):
        raise ValueError("Stale study")
    src = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {
            **m["helpers"],
            **q["helpers"],
            **signature(
                (
                    "audit_amount_selector",
                    "apply_amount_selector",
                    "summarize_amount_selector",
                )
            ),
        },
        "audit": AUDIT,
        "fit": q["fit"],
    }
    out = root / "number_rank"
    records = read(fit)["records"]
    rows = []
    for i in PILOT if first else range(1, 501):
        a, p = checked(ap, ai, i), checked(pp, pi, i)
        if a["input"]["number_projection"] != pi[f"case_{i:03d}.json"]:
            raise ValueError("Changed projection")
        rows.append(analyze(a, p, records))
    t = tables(rows)
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if (
            prev != src
            or any(
                {**r, "source": digest(out / "protocol.json")}
                != checked(out, idx, r["rank"])
                for r in rows
            )
            or any(
                render(v) != (Path("reports") / k).read_bytes()
                or render(v) != (out / "all" / k).read_bytes()
                for k, v in t.items()
            )
        ):
            raise ValueError("Changed ranks")
        print("Verified rank coverage")
        return
    seal(out, src, rows, first, t)
    if not first:
        print(render(t["number_ranks.csv"]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
