"""Compute retrospective proposal coverage for repeated development fits."""

import argparse
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from repeat_typed_grade import ALL, ARMS
from seam_fragments import signature

SOURCE = "b90a1790b9000d2c1bf2e18d95222d085110ee65b8c13b9141710d177e420a1a"
STAGES = ("valid", "panels", "both", "incidence", "oriented", "exact")
POOLS = (*ARMS, "union")


def summarize_one(r):
    coverage = {}
    for pool in POOLS:
        members = [
            r["runs"][s]["scores"][a] for s in ALL for a in ARMS if pool in (a, "union")
        ]
        for v in members:
            if not (
                v["both"] == v["panels"] * v["stitches"]
                and [v[k] for k in STAGES]
                == sorted((v[k] for k in STAGES), reverse=True)
            ):
                raise ValueError("Broken nesting")
        result = {k: sum(v[k] for v in members) for k in STAGES}
        if pool == "typed":
            for name in ("operations", "mode"):
                result[name] = sum(
                    r["runs"][s]["rules"][pool][name]["full_rule"] for s in ALL
                )
        coverage[pool] = result
    return {"coverage": coverage, "novel": r["novel"], "unseen": r["unseen"]}


def tables(rows):
    out = []
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if len(rows) == 500 and len(group) != n:
            raise ValueError("Split mismatch")
        if not group:
            continue
        for pool in POOLS:
            num = len(ALL) * (len(ARMS) if pool == "union" else 1)
            remaining = len(group)
            for key in group[0]["coverage"][pool]:
                counts = [r["coverage"][pool][key] for r in group]
                if any(v < 0 or v > num for v in counts):
                    raise ValueError("Invalid vote count")
                hit = sum(v > 0 for v in counts)
                first = remaining - hit if key in STAGES else ""
                if key in STAGES:
                    if first < 0:
                        raise ValueError("Impossible hierarchy")
                    remaining = hit
                out.append(
                    {
                        "support": tag,
                        "pool": pool,
                        "metric": key,
                        "n": len(group),
                        "candidates": num,
                        "total_hits": sum(counts),
                        "any": hit,
                        "none": len(group) - hit,
                        "one": counts.count(1),
                        "minority": sum(0 < 2 * v < num for v in counts),
                        "majority": sum(2 * v > num for v in counts),
                        "unanimous": counts.count(num),
                        "first_failure": first,
                    }
                )
    return {"repeated_coverage.csv": out}


def run(root, first, published):
    private(root)
    src = root / "typed_repeat_grade"
    meta, idx = inputs(src, "all", "repeat_typed_grade")
    if digest(src / "all/done.json") != SOURCE:
        raise ValueError("Different fits")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": {
            **meta["helpers"],
            **signature(("repeat_typed_grade", "check_plan_evidence")),
        },
        "plan": digest(Path("docs/repeated-coverage.md")),
        "archive": SOURCE,
    }
    out = root / "repeated_coverage"
    if published:
        old, ff = inputs(out, "all", Path(__file__).stem)
        if old != stamp:
            raise ValueError("Different study")
        rows = [checked(out, ff, i) for i in range(1, 501)]
        for item in rows:
            i = item["rank"]
            if item["input"] != idx[f"case_{i:03d}.json"] or any(
                item[k] != v for k, v in summarize_one(checked(src, idx, i)).items()
            ):
                raise ValueError("Different row")
        for name, t in tables(rows).items():
            if (
                render(t) != (out / "all" / name).read_bytes()
                or render(t) != (Path("reports") / name).read_bytes()
            ):
                raise ValueError("Changed aggregate")
        print("Verified coverage")
        return
    rows = [
        {
            "rank": i,
            "input": idx[f"case_{i:03d}.json"],
            **summarize_one(checked(src, idx, i)),
        }
        for i in (PILOT if first else range(1, 501))
    ]
    data = tables(rows)
    seal(out, stamp, rows, first, data)
    if not first:
        print(render(data["repeated_coverage.csv"][-6:]).decode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
