"""Separate the effect of changing panel names from new conditional reader scores."""

import argparse
import json
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import crossed_sets as cross

prev = cross.grade
levels = prev.levels
store = prev.store
pred = cross.pred
STUDY = "grade_crossed_sets"
ARMS = ("jj", "bb", "jb", "bj", "tj", "tb")
METRICS = ("roster", *levels.FIELDS, "kind", "donor", "full", "failed")
PAIRS = (
    ("bj", "jj"),
    ("jb", "jj"),
    ("bb", "bj"),
    ("bb", "jb"),
    ("tj", "jj"),
    ("tb", "bb"),
    ("tb", "tj"),
)


def check(items, sig, ref, reg):
    j, b, x, t, h = items
    if (
        any(
            any(v["input"][k] != sig[k] for k in (prev.prior, pred.STUDY))
            for v in (x, t, h)
        )
        or t["input"][cross.CROSS] != sig[cross.CROSS]
    ):
        raise ValueError("Input drift")
    target = prev.grade.old.structure(json.loads(ref["geometry_text"]))
    key = reg.keys(target)
    truth = prev.grade.expected(*prev.grade.reference(ref))
    desired = prev.ordered.counts(v[0] for v in truth.values())
    gt = prev.annotated(target, truth=truth)
    rings = {m: prev.rings(gt, m == "sewn") for m in ("sewn", "exact")}
    plans = {
        "jj": j["plans"]["joint"],
        "bb": b["plans"]["both"],
        "bj": x["plans"]["joint"],
        "jb": x["plans"]["both"],
        "tj": t["plans"]["joint"],
        "tb": t["plans"]["both"],
    }
    rosters = {
        "t": sorted(target[0]),
        "j": plans["jj"].get("slots"),
        "b": plans["bb"].get("slots"),
    }
    results = {}
    for arm, plan in plans.items():
        if "actions" not in plan:
            if "failure" not in plan:
                raise ValueError("Missing failure")
            result = {k: int(k == "failed") for k in METRICS}
        else:
            if plan["slots"] != rosters[arm[0]]:
                raise ValueError("Unexpected roster")
            g = levels.compare(reg.keys(levels.named(plan)), key)
            d = prev.ordered.judge(
                plan,
                plan["operations"],
                rings,
                desired,
                {"exact": g["exact"], "sewn": g["oriented"]},
            )
            result = {
                "roster": int(plan["slots"] == rosters["t"]),
                **g,
                **{k: d[k] for k in ("kind", "donor", "full")},
                "failed": 0,
            }
        if arm in ("jj", "bb"):
            old = h["results"]["joint" if arm == "jj" else "both"]
            if any(result[k] != old[k] for k in METRICS if k != "roster"):
                raise ValueError("Diagonal drift")
        results[arm] = result
    return {
        **{k: h[k] for k in (*prev.GROUPS, "group") if k != "all"},
        "same": int(rosters["j"] is not None and rosters["j"] == rosters["b"]),
        "results": results,
    }


def tables(rows):
    counts = []
    effects = []
    for g, n in prev.GROUPS.items():
        sub = [v for v in rows if g == "all" or v[g]]
        if len(sub) != n:
            raise ValueError("Incorrect group")
        for k in ARMS:
            counts.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "same": sum(v["same"] for v in sub),
                    **{m: sum(v["results"][k][m] for v in sub) for m in METRICS},
                }
            )
        for k, c in PAIRS:
            for m in ("incidence", "oriented", "full"):
                diff = [v["results"][k][m] - v["results"][c][m] for v in sub]
                effects.append(
                    {
                        "group": g,
                        "arm": k,
                        "control": c,
                        "metric": m,
                        "higher": diff.count(1),
                        "lower": diff.count(-1),
                    }
                )
    return {"crossed_sets.csv": counts, "crossed_sets_pairs.csv": effects}


def run(root, paired, refs, receipt, names, full, published):
    src = read(root / cross.NAMES / "protocol.json")
    old = read(root / prev.STUDY / "protocol.json")
    if (
        src["code"] != digest(Path(cross.__file__))
        or old["code"] != digest(Path(prev.__file__))
        or src["spec"] != digest(cross.SPEC)
        or src["refs"] != old["refs"]
        or src["refs"] != digest(refs)
        or src["paired"] != old["paired"]
        or src["paired"] != digest(paired / "paired.json")
        or any(
            src["archives"][k] != old["archives"][k] for k in (prev.prior, pred.STUDY)
        )
    ):
        raise ValueError("Study drift")
    tag = {
        "archives": {**src["archives"], cross.NAMES: names, prev.STUDY: receipt},
        "spec": src["spec"],
        "code": digest(Path(__file__)),
        "refs": src["refs"],
        "paired": src["paired"],
        "modules": [
            digest(Path(k.__file__)) for k in (cross, prev, levels, prev.ordered, store)
        ],
        "helpers": old["helpers"],
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    reg = levels.Registry()
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: check(items, sig, pop[i - 1], reg),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    for k in ("receipt", "names"):
        p.add_argument(k)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
