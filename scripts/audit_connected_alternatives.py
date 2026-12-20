"""Bound exact command opportunities over all pre-truncation connected donor joins."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from generate_connected_donors import join, library, make_reader, port_key
from grade_connected_donors import SEALED
from grade_connected_readers import repairs
from grade_panel_inventory import SUBSETS
from paired_program_peers import archive
from predict_connected_readers import catalog
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

PLAN = Path("docs/connected-alternatives.md")
HISTORY = "1648fcb43bedfe76ca0e8f4dcae4dbded58614788947eaae9c0f8a0ba8a95177"


def candidates(near, pieces):
    seen = defaultdict(list)
    for j, src in enumerate(near[:32]):
        for k, b in enumerate(pieces(src)):
            for i, h, a in seen[port_key(b, True)]:
                if a[0].keys().isdisjoint(b[0]):
                    yield (i + j, j, i, h, k), a, b
        for k, b in enumerate(pieces(src)):
            seen[port_key(b)].append((j, k, b))


def possible(a, b, sizes, count):
    return (
        len(a[0]) + len(b[0]) == len(sizes)
        and len(a[1]) + len(b[1]) + len(a[2]) == count
        and sorted((*a[0].values(), *b[0].values())) == sizes
    )


def stage(score):
    return sum(score[k] for k in ("exact", "exact_kind", "exact_roles", "exact_full"))


def evaluate(item, old, ref, bank, pieces):
    target = structure(json.loads(ref["geometry_text"]))
    goal = rings(annotated(target, truth=expected(*reference(ref))), False)
    key = contour_key(*target)
    sizes = sorted(target[0].values())
    near = item["neighbors"]
    rows, lists = catalog(item, bank, pieces)
    top = any(contour_key(*r[0][:2]) == key for r in rows[:32])
    live = [
        j for j in lists["distance"] if j >= 64 and contour_key(*rows[j][0][:2]) == key
    ]
    base = stage(old["scores"]["distance"]["copy"])
    if len(live) > 1 or (live and top) or ((top or live) and not base):
        raise ValueError("Retained contour changed")
    total = filtered = 0
    support = []
    for rank, a, b in candidates(near, pieces):
        total += 1
        if not possible(a, b, sizes, len(target[1])):
            continue
        filtered += 1
        plan, d = join(a, b)
        if contour_key(*plan[:2]) != key:
            continue
        ann = rings(annotated(plan[:2], ops=plan[2]), False)
        v = match(ann, goal)
        if not v:
            raise ValueError("No exact correspondence")
        edit = None
        if old["unseen"]:
            ports = {x for p, q, _ in plan[1][-len(a[2]) :] for x in (p, q)}
            edit = repairs(ann, goal, ports)
            if (v >= 3) != (edit["errors"] == 0):
                raise ValueError("Inconsistent edit counts")
        support.append((rank, d, v, edit))
    if total != item["pairs"]:
        raise ValueError("Missing joins")
    support.sort()
    if support and not top:
        rank, d, v, _ = support[0]
        _, j, i, h, k = rank
        if live:
            if item["distance"][live[0] - 64] != [i, h, j, k, d] or base != v:
                raise ValueError("First representative drift")
        elif len(item["distance"]) < 32:
            raise ValueError("Missing retained witness")
        else:
            ii, _, jj, _, _ = item["distance"][-1]
            last = item["distance"][-1]
            if rank <= (ii + jj, jj, ii, last[1], last[3]):
                raise ValueError("Wrong cutoff")
    elif live:
        raise ValueError("No source witness")
    if old["unseen"] and bool(live) != bool(base):
        raise ValueError("Unexpected source")
    best = max([base] + [r[2] for r in support])
    return {
        "unseen": old["unseen"],
        "novel": old["novel"],
        "total": total,
        "filtered": filtered,
        "base": base,
        "same": best if base else 0,
        "all": best,
        "support": [[list(rank), d, v, edit] for rank, d, v, edit in support],
    }


def tables(rows):
    counts = []
    flow = []
    for sub, n in SUBSETS:
        group = [r for r in rows if sub == "all" or r[sub]]
        if len(group) != n:
            raise ValueError("Cohort changed")
        for mode in ("base", "same", "all"):
            counts.append(
                {
                    "subset": sub,
                    "n": n,
                    "scope": mode,
                    **{
                        k: sum(r[mode] >= j for r in group)
                        for j, k in enumerate(("exact", "kind", "roles", "full"), 1)
                    },
                }
            )
        for band in ("retained", "missing"):
            part = [
                r
                for r in group
                if r["support"] and bool(r["base"]) == (band == "retained")
            ]
            flow.append(
                {
                    "subset": sub,
                    "all_pairs": sum(r["total"] for r in group),
                    "filtered": sum(r["filtered"] for r in group),
                    "band": band,
                    "images": len(part),
                    "matches": sum(len(r["support"]) for r in part),
                    "several": sum(len(r["support"]) > 1 for r in part),
                    "role_hits": sum(
                        any(v >= 3 for _, _, v, _ in r["support"]) for r in part
                    ),
                    "crossing_only": sum(
                        any(e["interface"] for _, _, _, e in r["support"]) for r in part
                    )
                    if sub != "all"
                    else "",
                    "best_errors": sum(
                        min(e["errors"] for _, _, _, e in r["support"]) for r in part
                    )
                    if sub != "all"
                    else "",
                }
            )
    return {"alternatives_counts.csv": counts, "alternatives_flow.csv": flow}


def run(paired, refs, root, first, published):
    src = root / "connected_donors"
    prev = root / "connected_reread"
    path = root / "connected_alternatives"
    _, idx = inputs(src, "all", "generate_connected_donors")
    meta, prior = inputs(prev, "all", "grade_connected_readers")
    if (
        digest(src / "all/done.json") != SEALED
        or digest(prev / "all/done.json") != HISTORY
        or meta["refs"] != digest(refs)
    ):
        raise ValueError("Source drift")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "sources": [SEALED, HISTORY],
        "refs": digest(refs),
        "helpers": signature(
            (
                "grade_connected_donors",
                "grade_connected_readers",
                "predict_connected_readers",
                "generate_connected_donors",
                "grade_panel_inventory",
                "audit_ordered_instructions",
                "score_rule_recovery",
                "score_stitch_program",
                "score_coupled_images",
                "stitch_topology",
                "paired_program_peers",
            )
        ),
    }
    truth = cohort(paired, refs)
    bank = library(paired)
    pieces = make_reader(bank)

    def one(i, name):
        item = checked(src, idx, i)
        old = checked(prev, prior, i)
        if old["input"][0] != idx[name]:
            raise ValueError("Wrong donor archive")
        return {
            "input": [idx[name], prior[name]],
            **evaluate(item, old, truth[i - 1], bank, pieces),
        }

    if published:
        record, out_idx = inputs(path, "all", Path(__file__).stem)
        if record != stamp:
            raise ValueError("Protocol drift")
        rows = []
        for i in range(1, 501):
            row = one(i, f"case_{i:03d}.json")
            saved = checked(path, out_idx, i)
            if any(saved[k] != v for k, v in row.items()):
                raise ValueError("Verdict drift")
            rows.append(row)
        for k, v in tables(rows).items():
            if (
                render(v) != (path / "all" / k).read_bytes()
                or render(v) != (Path("reports") / k).read_bytes()
            ):
                raise ValueError("Changed table")
        print("Reproduced complete alternative counts")
        return
    archive(path, stamp, first, one, tables)
    folder = path / ("first" if first else "all")
    for f in sorted(folder.glob("*.csv")):
        print(f.name, digest(f))
    print(digest(folder / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--first", action="store_true")
    flags.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
