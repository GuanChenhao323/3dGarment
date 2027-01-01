"""Locate residual multiplicity errors after inserting a true omitted group."""

import argparse
import json
from collections import Counter
from pathlib import Path

from anonymous_pattern import name
from check_plan_evidence import render
from predict_stitch_program import digest, read

from experiments.structure import grade_forced_panel_groups as grade

pred = grade.pred
store = pred.store.old
REPORT = Path("reports/forced_panel_residuals.csv")
RECEIPT = "b6ce968d802afd336c5ff74a0cde2c0040d3cc82f77f1de88eb7e9b541a64220"


def named(p):
    slots = {name(i): s for i, s in enumerate(p["slots"])}
    return Counter(
        tuple(sorted((slots[a[0]], slots[b[0]]))) for a, b, _ in p["stitches"]
    )


def compare(members, target, old, new):
    counts = Counter()
    for a, b in set(target) | set(old) | set(new):
        pair = a, b
        touches = (a in members) + (b in members)
        change = new[pair] - target[pair]
        if touches and old[pair]:
            raise ValueError("Not absent")
        if not change:
            continue
        side = ("elsewhere", "crossing", "inside")[touches]
        counts[side] += abs(change)
        counts["loops" if a == b else "distinct"] += abs(change)
        counts["lost" if change < 0 else "extra"] += abs(change)
        if not touches:
            if old[pair] == new[pair]:
                counts["unchanged"] += abs(change)
            if old[pair] == target[pair]:
                counts["introduced"] += abs(change)
    return counts


def run(root, paired, refs, full, published):
    store.private(root)
    path = root / grade.STUDY
    cfg = read(path / "protocol.json")
    if (
        cfg["code"] != digest(Path(grade.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Unpaired references")
    sealed = store.bind(path, RECEIPT)
    raw = pred.pred.base.STUDY
    ids = {k: store.bind(root / k, cfg["archives"][k]) for k in (raw, pred.STUDY)}
    spec = read(root / pred.pred.STUDY / "protocol.json")
    if (
        digest(root / pred.pred.STUDY / "protocol.json")
        != read(root / pred.STUDY / "protocol.json")["base"]
    ):
        raise ValueError("Groups changed")
    cohort = grade.base.old.cohort(paired, refs)
    rows = []
    for i in range(1, 501 if full else 9):
        z = store.checked(path, sealed, i)
        if any(z["input"][k] != v[f"case_{i:03d}.json"] for k, v in ids.items()):
            raise ValueError("Different candidates")
        h = store.checked(root / raw, ids[raw], i)["plans"]["height"]
        plans = store.checked(root / pred.STUDY, ids[pred.STUDY], i)["choices"]
        panels, stitches = grade.base.old.structure(
            json.loads(cohort[i - 1]["geometry_text"])
        )
        target = Counter(tuple(sorted((a[0], b[0]))) for a, b, _ in stitches)
        for c, v in zip(plans, z["choices"], strict=True):
            if not v["hit"] or not v["panels"] or v["stitches"]:
                continue
            p = c["plan"]
            members = {
                spec["keys"][j][0]
                for j in spec["groups"][c["group"]]
                if len(spec["keys"][j]) == 1
            }
            if (
                not members <= set(panels) & set(p["slots"])
                or members & set(h["slots"])
                or len(p["slots"]) != len(panels)
            ):
                raise ValueError("Wrong selection")
            counts = compare(members, target, named(h), named(p))
            if (
                counts["extra"] - counts["lost"] != v["stitch_delta"]
                or not v["stitch_delta"]
            ):
                raise ValueError("Count mismatch")
            rows.append((i, z, v, counts))
    out = []
    for g in ("all", "unseen", "novel", "missing"):
        sub = [r for r in rows if g == "all" or r[1][g]]
        for exact in (0, 1):
            seq = [r for r in sub if r[2]["roster"] == exact]
            totals = [r[3] for r in seq]
            out.append(
                {
                    "group": g,
                    "exact_set": exact,
                    "attempts": len(seq),
                    "images": len({r[0] for r in seq}),
                    "only_group": sum(not v["elsewhere"] for v in totals),
                    "only_elsewhere": sum(
                        not (v["crossing"] + v["inside"]) for v in totals
                    ),
                    "all_preexisting": sum(
                        v["unchanged"] == v["lost"] + v["extra"] for v in totals
                    ),
                    **{
                        k: sum(v[k] for v in totals)
                        for k in (
                            "crossing",
                            "inside",
                            "elsewhere",
                            "unchanged",
                            "introduced",
                            "loops",
                            "distinct",
                            "lost",
                            "extra",
                        )
                    },
                }
            )
    b = render(out)
    if published and full and REPORT.read_bytes() != b:
        raise ValueError("Wrong residuals")
    print(b.decode("ascii"), end="")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
