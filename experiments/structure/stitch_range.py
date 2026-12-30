"""Diagnose signed stitch-count errors using sealed development plans only."""

import argparse
import json
from pathlib import Path

from anonymous_pattern import FREE
from predict_stitch_program import digest, read
from stitch_topology import structure

from experiments.structure import audit_edit_margin as audit

grade = audit.grade
gen = grade.gen
sel = gen.sel
STUDY = "stitch_range"
ARCHIVES = {
    **sel.ARCHIVES,
    sel.STUDY: gen.SELECTION,
    gen.STUDY: "3f146c60a29e90c07ea6563e3a730812f42758b787a2fe67fe4ab466b898c1bf",
    grade.STUDY: "05e7009d365f9775241f5881a4ef770d3adf8137b87d66395aa7d8faa36dd16f",
    grade.prior.STUDY: grade.HISTORY,
}
GROUPS = ("seven", "sum", "margin", "pool")


def stats(options, p, s):
    if not options:
        raise ValueError("Empty pool")
    deltas = {b - s for _, b, _ in options}
    gap = min(map(abs, deltas))
    return {
        k: int(v)
        for k, v in {
            "hit": not gap,
            "short": max(deltas) < 0,
            "long": min(deltas) > 0,
            "interior": bool(gap and min(deltas) < 0 < max(deltas)),
            "one": gap == 1,
            "two": gap == 2,
            "larger": gap >= 3,
            "roster": bool(gap and any(a == p for a, b, c in options)),
            "can_add": bool(
                gap and any(a == p and 0 < 2 * (s - b) <= c for a, b, c in options)
            ),
        }.items()
    }


def measure(plan, score, p, s):
    audit.graph(plan)
    a = len(plan["slots"])
    b = len(plan["stitches"])
    c = plan["actions"].count(FREE)
    if a + 2 * b + c != len(plan["actions"]) or (
        a == p,
        b == s,
        (a, b) == (p, s),
    ) != tuple(score[k] for k in ("panels", "stitches", "both")):
        raise ValueError("Inconsistent count")
    return a, b, c


def evaluate(items, sig, ref):
    height, old, new, choice, changes, graded, hist = items
    if (
        any(choice["input"][k] != sig[k] for k in sel.ARCHIVES)
        or hist["input"][sel.STUDY] != sig[sel.STUDY]
        or changes["input"][sel.STUDY] != sig[sel.STUDY]
        or any(
            graded["input"][k] != sig[k]
            for k in (gen.STUDY, grade.prior.STUDY, sel.STUDY)
        )
    ):
        raise ValueError("Wrong image")
    sizes, links = structure(json.loads(ref["geometry_text"]))
    p, s = len(sizes), len(links)
    plans = {"height": height["plans"]["height"], **old["plans"], **new["plans"]}
    sets = {"seven": [measure(plans[k], hist["outputs"][k], p, s) for k in sel.ARMS]}
    for arm in gen.ARMS:
        pairs = zip(
            changes["plans"][arm]["entries"], graded["scores"][arm], strict=True
        )
        sets[arm] = [measure(x, y, p, s) for x, y in pairs]
        if sets[arm][0] != sets["seven"][0]:
            raise ValueError("Anchor changed")
    sets["pool"] = [plan for pool in sets.values() for plan in pool]
    results = {k: stats(v, p, s) for k, v in sets.items()}
    for k in GROUPS[:-1]:
        if (
            results[k]["hit"]
            != graded["outputs"][k if k == "seven" else k + "_list"]["stitches"]
        ):
            raise ValueError("Union drift")
    return {
        **{k: graded[k] for k in ("novel", "unseen", "missing")},
        "results": results,
    }


def tables(rows):
    out = []
    for group, n in {**grade.old.SUPPORT, "missing": 26}.items():
        seq = [r for r in rows if group == "all" or r[group]]
        if len(seq) != n:
            raise ValueError("Cohort")
        for k in GROUPS:
            z = [r["results"][k] for r in seq]
            out.append(
                {
                    "group": group,
                    "arm": k,
                    "n": n,
                    **{m: sum(r[m] for r in z) for m in z[0]},
                }
            )
    return {"stitch_range.csv": out}


def run(root, paired, refs, full, published):
    meta = read(root / grade.STUDY / "protocol.json")
    if digest(paired / "paired.json") != meta["paired"] or digest(refs) != meta["refs"]:
        raise ValueError("Changed inputs")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(Path("docs/stitch-range.md")),
        "parent": digest(root / grade.STUDY / "protocol.json"),
        "modules": [digest(Path(m.__file__)) for m in (audit, grade, gen.store, sel)],
    }
    if full:
        gen.store.old.base.check(root / STUDY, "first")
    pop = grade.old.old.cohort(paired, refs)
    gen.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
