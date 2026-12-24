"""Independently recompute all six errors in the primary group, including support."""

import argparse
import csv
import math
import sys
from pathlib import Path
from statistics import fmean

from experiments.structure import grade_conditional_image_amount as grade

old = grade.old


def errors(values, ratio, receiving):
    # Apply the candidate multiplier to the same receiving curve, then undo
    # gathering using the reference instruction. Compare on the receiving side.
    return {k: abs(receiving * v / ratio - receiving) for k, v in values.items()}


def summary(items):
    rows = []
    for label, seq in (
        ("all", items),
        ("supported", [v for v in items if v[0] >= 8]),
        ("fallback", [v for v in items if v[0] < 8]),
    ):
        for arm in ("image", "rotated"):
            a = [v["geometry"] for _, v, _ in seq]
            b = [v[arm] for _, v, _ in seq]
            move = [d[arm] for _, _, d in seq]
            rows.append(
                {
                    "group": label,
                    "arm": arm,
                    "n": len(a),
                    "full64": sum(t == 64 for t, _, _ in seq),
                    "move_sum_mm": format(math.fsum(move), ".8f"),
                    "error_delta_sum_mm": format(math.fsum(b) - math.fsum(a), ".8f"),
                    "better": sum(y < x - 1e-9 for x, y in zip(a, b, strict=True)),
                    "worse": sum(y > x + 1e-9 for x, y in zip(a, b, strict=True)),
                    "gained": sum(y <= 3 < x for x, y in zip(a, b, strict=True)),
                    "lost": sum(x <= 3 < y for x, y in zip(a, b, strict=True)),
                }
            )
    return rows


def run(root, paired, refs, receipt, cells=False):
    folder = root / ("grade_conditional_cells" if cells else grade.STUDY)
    inputs = "conditional_cells/full" if cells else "conditional_image_amount/full"
    idx = old.bind(folder, receipt)
    tag = old.read(folder / "protocol.json")
    if tag["paired"] != old.digest(paired / "paired.json") or tag["refs"] != old.digest(
        refs
    ):
        raise ValueError("Reference drift")
    sources = {k: old.bind(root / k, v) for k, v in tag["archives"].items()}
    database = old.cohort(paired, refs)
    primary = []
    items = []
    for i in range(1, 501):
        row = old.checked(folder, idx, i)
        f = f"case_{i:03d}.json"
        for k, j in (
            ("draw", 1),
            ("closure_localization", 2),
            ("gather_separation", 3),
            (inputs, 4),
        ):
            if sources[k][f] != row["input"][j]:
                raise ValueError("Source order")
        s = old.checked(root / "gather_separation", sources["gather_separation"], i)
        if not (s["group"] == "separated" and s["sides"]):
            continue
        loc = old.checked(
            root / "closure_localization", sources["closure_localization"], i
        )
        raw = old.checked(root / "draw", sources["draw"], i)
        pred = old.checked(
            root / inputs,
            sources[inputs],
            i,
        )["pred"]
        gt, decl = grade.src.base.reference(database[i - 1])
        mapping = {tuple(u): tuple(v) for u, v in loc["addresses"]}
        seams = raw["drawings"][raw["owners"]["joint"]]["free"]["drawing"]["geometry"][
            "stitches"
        ]
        case = []
        used = set()
        for t in pred:
            ends = seams[t["stitch"]]
            donor = mapping[tuple(ends[t["side"]])]
            rec = mapping[tuple(ends[1 - t["side"]])]
            rel = decl.seam_relation_for_stitch(donor, rec)
            if (
                rel.type != "gather"
                or tuple(rel.args["a"]) != donor
                or tuple(rel.args["b"]) != rec
                or (donor, rec) in used
            ):
                raise ValueError("Unverified direction")
            used.add((donor, rec))
            r = rel.args["r"]
            y = gt.edge(rec).length()
            z = errors(t["values"], r, y)
            d = {
                k: y * abs(v - t["values"]["geometry"]) / r
                for k, v in t["values"].items()
            }
            items.append((t["n"], z, d))
            case.append(z)
        if (
            len(case) != row["target"]
            or sum(t["n"] >= 8 for t in pred) != row["usable"]
        ):
            raise ValueError("Missing gather")
        for k in grade.ARMS:
            v = [z[k] for z in case]
            a = row["scores"][k]
            if (
                abs(fmean(v) - a["mean"]) > 1e-8
                or sum(x <= 3 for x in v) != a["hits"]
                or int(max(v) <= 3) != a["complete"]
            ):
                raise ValueError("Error replay")
        primary.append(i)
    if len(primary) != 70:
        raise ValueError("Primary subset")
    table = summary(items)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--cells", action="store_true")
    run(**vars(p.parse_args()))
