"""Evaluate the crossed arm and isolate the effect of agreements and disputes."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_site_choice import NEUTRAL, advance, measure
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from seam_fragments import signature
from separate_dispute import CHOICE, cross
from stitch_topology import structure

FILES = {
    "separate_dispute": "separate_dispute",
    "site_choice": "site_choice",
    "site_grade": "grade_site_choice",
    "neutral_grade": "grade_neutral_joint",
}
GRADE = "ed70b054e8bdd52a39ecbb611a4e7090d4bd8448ebc6f3aedd6795a5febda0b3"
ARMS = ("no_ease", "bisector", "separate", "crossed")


def evaluate(d, site, grade, n):
    prev = {k: site["entries"][site["owners"][k]] for k in ARMS[:3]}
    if (
        cross(prev["separate"]["goal"], prev["bisector"]["goal"], site["votes"])
        != d["goal"]
    ):
        raise ValueError("Wrong crossed goals")
    scores = {k: grade["scores"][k] for k in prev}
    k = d["reuse"]
    ops = n["proof"]["initial"]["ops"]
    if len(ops) != grade["matched"]:
        raise ValueError("Match drift")
    if k == "computed":
        graph = structure(prev["separate"]["drawing"]["geometry"])
        scores["crossed"] = measure(d["drawing"], ops, graph)
    else:
        if any(d[u] != v for u, v in prev[k].items()):
            raise ValueError("Wrong cache hit")
        scores["crossed"] = scores[k]
    return {
        "scores": scores,
        "complete": grade["complete"],
        "matched": len(ops),
        "reuse": k,
    }


def summarize(rows, k):
    s = [r["scores"][k] for r in rows]
    return {
        "arm": k,
        "images": len(s),
        "excluded": sum(len(v["exclusions"]) for v in s),
        "over": sum(len(v["over"]) for v in s),
        "cut": sum(v["cut"] for v in s),
        "rejected": sum(v["rejected"] for v in s),
        "clear": sum(
            int(r["complete"] and not v["rejected"] and not v["exclusions"])
            for r, v in zip(rows, s, strict=True)
        ),
    }


def compare(rows, k, base):
    out = {"arm": k, "vs": base}
    for field in ("exclusions", "over", "cut"):
        change = []
        for r in rows:
            src = r["scores"][base][field]
            dst = r["scores"][k][field]
            if field == "cut":
                change.append((int(src > dst), int(dst > src)))
            else:
                change.append((len(set(src) - set(dst)), len(set(dst) - set(src))))
        out.update(
            {
                field + "_repaired": sum(x for x, y in change),
                field + "_new": sum(y for x, y in change),
                field + "_better": sum(x > y for x, y in change),
                field + "_worse": sum(x < y for x, y in change),
            }
        )
    return out


def tables(rows):
    if (
        len(rows) != 500
        or sum(r["matched"] for r in rows) != 10138
        or sum(r["complete"] for r in rows) != 181
    ):
        raise ValueError("Different evaluation")
    s = [summarize(rows, k) for k in ARMS]
    if [z["excluded"] for z in s[:3]] != [466, 423, 407]:
        raise ValueError("Wrong comparators")
    pairs = [
        compare(rows, a, b)
        for a, b in (
            ("crossed", "separate"),
            ("bisector", "no_ease"),
            ("crossed", "bisector"),
            ("separate", "no_ease"),
        )
    ]
    gate = {
        "advance": advance(s[3], s[2], s[2]),
        **{k: sum(r["reuse"] == k for r in rows) for k in ("computed", *ARMS[:3])},
    }
    return {
        "dispute_scores.csv": s,
        "dispute_pairs.csv": pairs,
        "dispute_gate.csv": [gate],
    }


def run(root, first, published):
    private(root)
    src = {k: inputs(root / k, "all", u) for k, u in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    d, s, g, n = [m for m, f in src.values()]
    if not (
        h["separate_dispute"]
        == "fedeed4dabd5bf37a2be6db4fb5d14caf8003cf18f303b271b90fff1129e06b0"
        and h["site_choice"]
        == d["sources"]["site_choice"]
        == g["sources"]["site_choice"]
        == CHOICE
        and h["site_grade"] == GRADE
        and h["neutral_grade"] == g["sources"]["neutral_grade"] == NEUTRAL
        and d["plan"] == digest(Path("docs/separate-dispute.md"))
    ):
        raise ValueError("Protocol drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "helpers": {**d["helpers"], **g["helpers"], **signature(FILES.values())},
        "sources": h,
        "plan": d["plan"],
    }
    out = root / "dispute_grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, f, i) for i in range(1, 501)])
        if meta != prev or any(
            render(v) != q.read_bytes()
            for k, v in data.items()
            for q in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published report drift")
        print("Verified crossed intervention")
        return
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (m, f) in src.items()}
        d, s, g, n = [checked(root / k, f, i) for k, (m, f) in src.items()]
        if not (
            d["input"]["site_choice"] == sig["site_choice"] == g["input"]["site_choice"]
            and g["input"]["neutral_grade"] == sig["neutral_grade"]
        ):
            raise ValueError("Image drift")
        rows.append({"rank": i, "input": sig, **evaluate(d, s, g, n)})
        if i % 100 == 0:
            print("graded", i, flush=True)
    seal(out, meta, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
