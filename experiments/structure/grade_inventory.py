"""Check graph and program recovery on the sealed single-reader predictions."""

import argparse
import json
from pathlib import Path

from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_command_totals as ordered
from experiments.structure import grade_graph_confidence as parent
from experiments.structure import predict_design_inventory as pred

STUDY = "grade_design_inventory"
SPEC = Path("docs/design-inventory-ordered.md")
ARMS = ("joint", *pred.fit.ARMS)
store = pred.store
grade = parent.old.grade
prior = pred.original.STUDY
FIELDS = (*parent.FIELDS, "full", "lookup", "exact_full")
GROUPS = {"all": 500, "unseen": 111, "novel": 42, "missing": 116, "novel_missing": 30}


def evaluate(items, sig, ref):
    row, control, history = items
    if (
        row["input"][prior] != sig[prior]
        or history["input"][prior] != sig[prior]
        or set(row["plans"]) != set(pred.fit.ARMS)
    ):
        raise ValueError("Pairing mismatch")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    desired = ordered.counts(v[0] for v in truth.values())
    gt = annotated(target, truth=truth)
    rings_gt = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    out = {}
    for k, v in {"joint": control["plans"]["joint"], **row["plans"]}.items():
        z = grade.grade(v, target, truth)
        if k == "joint" and any(
            z[m] != history["results"]["joint"][m] for m in parent.FIELDS
        ):
            raise ValueError("Control drift")
        structure = {"exact": z["exact"], "sewn": z["oriented"]}
        direct = ordered.judge(v, v.get("operations"), rings_gt, desired, structure)
        modal = ordered.judge(v, v.get("mode"), rings_gt, desired, structure)
        out[k] = {
            **{
                m: z[m]
                for m in (*parent.FIELDS, "failed", "mode_named", "hits", "complete")
            },
            **direct,
            "lookup": modal["full"],
            "lookup_exact": modal["exact_full"],
            "better": int(direct["full"] > modal["full"]),
            "worse": int(direct["full"] < modal["full"]),
        }
    missing = not history["results"]["any"]["incidence"]
    return {
        **{k: history[k] for k in ("group", "unseen", "novel")},
        "missing": missing,
        "novel_missing": bool(history["novel"] and missing),
        "results": out,
    }


def tables(rows):
    t = {}
    pairs = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        if len(sub) != n:
            raise ValueError("Population drift")
        for k in ARMS:
            t[g, k] = {
                "group": g,
                "arm": k,
                "n": n,
                **{
                    m: sum(r["results"][k][m] for r in sub)
                    for m in sub[0]["results"][k]
                },
            }
        if g in ("all", "novel", "unseen"):
            for k in ("joint", "local", "inventory"):
                diff = [
                    [r["results"]["program"][m] - r["results"][k][m] for m in FIELDS]
                    for r in sub
                ]
                pairs.extend(
                    {"group": g, "control": k, **s}
                    for s in parent.old.intervals(sub, FIELDS, diff)
                )
    a, j = t["all", "program"], t["all", "joint"]
    gate = {
        "five": int(a["incidence"] >= j["incidence"] + 5),
        "retain": int(a["oriented"] >= j["oriented"] and a["named"] >= j["named"]),
        "novel": int(
            t["novel", "program"]["incidence"] >= t["novel", "joint"]["incidence"]
        ),
        "groups": int(
            a["incidence"]
            > max(t["all", k]["incidence"] for k in ("inventory", "local"))
        ),
    }
    return {
        "design_inventory_scores.csv": list(t.values()),
        "design_inventory_pairs.csv": pairs,
        "design_inventory_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


def run(root, paired, refs, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / parent.old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.fit.SPEC)
        or cfg["archives"] != {prior: pred.CONTROL}
        or old["code"] != digest(Path(parent.old.__file__))
    ):
        raise ValueError("Inconsistent evaluation")
    tag = {
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "ordered": digest(SPEC),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            pred.STUDY: archive,
            prior: pred.CONTROL,
            parent.old.STUDY: parent.SOURCE,
        },
        "modules": [
            digest(Path(m.__file__)) for m in (pred, grade, store, ordered, parent.old)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "score_rule_recovery",
                "score_stitch_program",
                "audit_ordered_instructions",
                "grade_conditional_links",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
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
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
