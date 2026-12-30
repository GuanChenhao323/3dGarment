"""Decompose joint instruction failures with a consistent witness per design."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import contact_dictionary as cap
from experiments.structure import grade_simultaneous_transfer as present

store = cap.store
lists = cap.lists
SPEC = Path("docs/layout-scale-reach.md")
STUDY = "layout_scale_reach"
PLAN = cap.menu.pred.STUDY
DRAW = present.old.pred.STUDY
COUNT = "command_count_grade"
ARCHIVES = {
    cap.STUDY: "66da3c6e496d97033eb4b6fcd52dd1fbd0208b7d7c117a8cee71ee410aa2a043",
    PLAN: cap.menu.PLANS,
    DRAW: present.ARCHIVES[DRAW],
    COUNT: present.ARCHIVES[COUNT],
    cap.CONTACT: cap.SOURCE,
}
FIELDS = ("signed", "kind", "donor", "legal", "separate", "shared", "median")
CAUSES = ("order", "roles", "range", "switch", "amount", "pass")


def cause(selected, bundle):
    if not 0 <= selected <= bundle <= 7 or bool(selected) != bool(bundle):
        raise ValueError("Unnested feasibility")
    if not selected:
        return "order"
    if bundle < 3:
        return "roles"
    if bundle < 6:
        return "range"
    if selected < 6:
        return "switch"
    return "pass" if selected == 7 else "amount"


def evaluate(items, sig, ref, options, m):
    ceiling, control, draw, earlier, support, *extra = items
    if (
        ceiling["input"][cap.CONTACT] != sig[cap.CONTACT]
        or any(v["input"][PLAN] != sig[PLAN] for v in (draw, earlier, support))
        or draw["input"]["command_count_plans"]
        != earlier["input"]["command_count_plans"]
    ):
        raise ValueError("Different drawings")
    plan = control["plans"]["joint"]
    if (
        plan["operations"] != draw["rules"]["predicted"]
        or plan["stitches"] != draw["drawing"]["geometry"]["stitches"]
    ):
        raise ValueError("Plan drift")
    target = axis.rings(
        axis.annotated(
            axis.structure(json.loads(ref["geometry_text"])),
            truth=axis.expected(*axis.reference(ref)),
        ),
        True,
    )
    budget = ceiling["caps"]["sewn"]

    def solve(v, signed, expected):
        z = axis.solve(v, "operations", target, options, m) if signed else [0, 0]
        cause(*z)
        if any(
            (z[0] >= j) != bool(expected[k])
            for k, j in (("kind", 2), ("donor", 3), ("full", 7))
            if k in expected
        ):
            raise ValueError("Prediction mismatch")
        if any(
            (z[1] >= j) > budget[k]
            for k, j in (
                ("order", 1),
                ("kind", 2),
                ("donor", 3),
                ("shared", 6),
                ("median", 7),
            )
        ):
            raise ValueError("Dictionary exceeded")
        return z

    results = {}
    for arm, codes in (
        ("emitted", plan["operations"]),
        ("mode", plan["mode"]),
        ("aligned", draw["rules"]["aligned"]),
    ):
        results[arm] = solve(
            {**plan, "operations": codes}, earlier["signed"], earlier["scores"][arm]
        )
    if len({z[1] for z in results.values()}) != 1:
        raise ValueError("Changed available roles on fixed slots")
    a, b = results["emitted"]
    for k, x in (("joint", a), ("bundle", b)):
        if any(
            (x >= j) != ceiling["fixed"][k + "_" + key]
            for j, key in ((1, "order"), (2, "kind"), (3, "donor"), (7, "full"))
        ):
            raise ValueError("S319 mismatch")
    detail = {}
    if extra:
        proposals, grades = extra
        if grades["input"][lists.pred.STUDY] != sig[lists.pred.STUDY] or any(
            v["input"][PLAN] != sig[PLAN] for v in extra
        ):
            raise ValueError("List mismatch")
        for k in lists.pred.ARMS:
            scores = [results["emitted"]]
            for v, g in zip(
                proposals["lists"][k], grades["alternatives"][k], strict=True
            ):
                scores.append(solve(v, g["oriented"], g))
            results[k] = [max(col) for col in zip(*scores, strict=True)]
            if int(results[k][0] == 7) != grades["results"][k]["full"]:
                raise ValueError("S352 mismatch")
            detail[k] = scores
    return {
        "category": ceiling["category"],
        "unseen": ceiling["unseen"],
        "novel": ceiling["novel"],
        "results": results,
        "lists": detail,
    }


def tables(rows):
    stats = []
    for g, n in {**cap.geo.GROUPS, "unseen": 111}.items():
        sub = [r for r in rows if g == "all" or r["category"] == g or r.get(g, False)]
        if len(sub) != n:
            raise ValueError("Changed group")
        for k in rows[0]["results"]:
            z = [r["results"][k] for r in sub]
            reasons = [cause(*v) for v in z]
            stats.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    **{
                        name + "_" + m: sum(v[i] >= j for v in z)
                        for i, name in enumerate(("selected", "available"))
                        for j, m in enumerate(FIELDS, 1)
                    },
                    **{"first_" + m: reasons.count(m) for m in CAUSES},
                }
            )
    return {
        "layout_scale_lists.csv"
        if rows[0]["lists"]
        else "layout_scale_reach.csv": stats
    }


def run(root, paired, refs, data, receipt, full, published):
    cfg, m = cap.menu.check(root, paired, refs)
    archives = ARCHIVES.copy()
    study = STUDY
    if receipt:
        source = read(root / lists.STUDY / "protocol.json")
        if source["code"] != digest(Path(lists.__file__)):
            raise ValueError("Changed grades")
        archives.update(
            {
                lists.pred.STUDY: source["archives"][lists.pred.STUDY],
                lists.STUDY: receipt,
            }
        )
        study += "_lists"
    for k in (cap.STUDY, COUNT, *([lists.STUDY] if receipt else [])):
        p = read(root / k / "protocol.json")
        if any(cfg[t] != p[t] for t in ("paired", "refs")):
            raise ValueError("Source drift")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": archives,
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [digest(Path(f.__file__)) for f in (store, lists, cap, cap.menu)],
        "helpers": signature(
            (
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "audit_ordered_instructions",
                "fit_bundle_axis",
                "predict_bundle_axis",
                "score_rule_recovery",
                "score_stitch_program",
            )
        ),
    }
    if full:
        store.old.base.check(root / study, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        study,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], options, m),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("--receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
