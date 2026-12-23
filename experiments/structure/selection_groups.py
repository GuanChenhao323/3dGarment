"""Attribute fixed S108 differences to availability and target structure groups."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_endpoint import locked
from plan_conditional_links import private
from predict_stitch_program import digest, read, record_json

from experiments.structure import choose_drawing as model
from experiments.structure import evaluate_walk as base
from experiments.structure import grade_choose_drawing as src

STUDY = "selection_groups"
SPEC = Path("docs/selection-groups.md")
CHOSEN = "327d45191aa24da984971c478935476585deb07b514dfdaddbf668868bc532d7"
GROUPS = "5078bbd459ab23be96106677bae78b22c257198267d6a077591dd14e6c39e25c"
NAMES = ("mixed", "equal", "lookup")
TESTS = [("mixed", c, "mixed") for c in ("geometry", "program", "lookup", "equal")] + [
    ("lookup", "equal", "mixed"),
    ("mixed", "mixed", "lookup"),
]
FIELDS = ("verified", "joint")


def term(vals, m):
    a, b = (model.key(v, m, j) for j, v in enumerate(vals))
    if a[0] + b[0]:
        return "failure"
    return next(
        (
            k
            for k, u, v in zip(
                ("status", "fraction", "unused", "excess", "motion"), a, b, strict=True
            )
            if u != v
        ),
        "tie",
    )


def case(raw, grade, labels):
    if (
        raw["input"] != labels["input"]["draw8"]
        or raw["choices"] != grade["choice"]
        or raw["choices"] != model.select(raw["values"])
    ):
        raise ValueError("Wrong pairing")
    present = [int(v is not None) for v in raw["values"]]
    availability = ("neither", "geometry", "program", "both")[
        present[0] + 2 * present[1]
    ]
    vals = {k: src.cell(grade, "mixed", k) for k in (*NAMES, *model.ARMS)}
    g, e = (vals[k]["verified"] for k in model.ARMS)
    if grade["discord"] != int(g != e):
        raise ValueError("Different discordance")
    out = {
        "availability": availability,
        "discord": int(g != e),
        "g": g,
        "e": e,
        "contour": labels["contour"],
        "sewn": labels["sewn"],
    }
    for m in NAMES:
        out[m] = {
            "term": term(raw["values"], m),
            "verified": vals[m]["verified"],
            "picked": vals[m]["program"],
        }
    out["deltas"] = [
        vals[m][k] - src.cell(grade, x, c)[k] for m, c, x in TESTS for k in FIELDS
    ]
    return out


def tables(rows):
    counts = []
    for m in NAMES:
        for group in ("availability", "term"):
            for label in (
                ("neither", "geometry", "program", "both")
                if group == "availability"
                else ("failure", "fraction", "excess", "motion", "tie")
            ):
                seq = [
                    r
                    for r in rows
                    if (r[group] if group == "availability" else r[m]["term"]) == label
                ]
                disc = [r for r in seq if r["discord"]]
                counts.append(
                    {
                        "selector": m,
                        "group": group,
                        "label": label,
                        "n": len(seq),
                        "picked_program": sum(r[m]["picked"] for r in seq),
                        "fixed_g": sum(r["g"] for r in seq),
                        "fixed_e": sum(r["e"] for r in seq),
                        "verified": sum(r[m]["verified"] for r in seq),
                        "discord": len(disc),
                        "won": sum(r[m]["verified"] for r in disc),
                    }
                )
    delta = np.array([r["deltas"] for r in rows])
    result = []
    for grouping in ("contour", "sewn"):
        b = cluster([r[grouping] for r in rows], delta)
        for (m, c, x, k), d, h in zip(
            [(*t, k) for t in TESTS for k in FIELDS], delta.T, b, strict=True
        ):
            result.append(
                {
                    "grouping": grouping,
                    "method": m,
                    "control": c,
                    "control_execute": x,
                    "metric": k,
                    "n": len(rows),
                    "gain": int(sum(d > 0)),
                    "loss": int(sum(d < 0)),
                    **h,
                }
            )
    return {"selection_groups.csv": result, "selection_terms.csv": counts}


def run(root, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    archives = []
    for d, t in (
        (root / model.STUDY, src.PRED),
        (root / src.STUDY, CHOSEN),
        (root / "grouped_generation", GROUPS),
    ):
        h = locked(d / "all/done.json", t)
        if h["source"] != digest(d / "protocol.json"):
            raise ValueError("Changed parent")
        archives.append((d, h["files"]))
    stamp = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "grade": CHOSEN,
        "groups": GROUPS,
        "model": digest(Path(model.__file__)),
        "src": digest(Path(src.__file__)),
        "cluster": digest(Path("scripts/cluster_plan_rules.py")),
    }
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol changed")
    for part, n in (("first", 8), ("all", 500)):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        rows = []
        for i in range(1, n + 1):
            f = out / f"case_{i:03d}.json"
            args = [checked(d, tab, i) for d, tab in archives[:2]]
            # The older grouped archive binds its source in the receipt only.
            folder, hashes = archives[2]
            group = folder / f.name
            if digest(group) != hashes[f.name]:
                raise ValueError("Changed target group")
            args.append(read(group))
            if any(v["rank"] != i for v in args):
                raise ValueError("Changed rank")
            obj = {"rank": i, "source": digest(out / "protocol.json"), **case(*args)}
            if not published and (part == "first" or i > 8):
                record_json(f, obj)
            if read(f) != obj:
                raise ValueError("Different grade")
            files[f.name] = digest(f)
            rows.append(obj)
        reports = tables(rows) if part == "all" else {}
        if not published:
            finish(out, part, files, reports)
        base.check(out, part)
        for name, t in reports.items():
            if render(t) != (out / part / name).read_bytes() or (
                published and render(t) != Path("reports", name).read_bytes()
            ):
                raise ValueError("Stale table")
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
