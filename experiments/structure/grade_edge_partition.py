"""Score two image planners on the same independent sewing graphs and commands."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import connectivity_levels as levels
from experiments.structure import grade_command_totals as ordered
from experiments.structure import grade_graph_confidence as parent
from experiments.structure import layout_scale_reach as reach
from experiments.structure import predict_edge_partition as pred

STUDY = "grade_edge_partition"
SPEC = Path("docs/edge-partition.md")
ARMS = ("joint", "balanced")
store = pred.store
grade = parent.old.grade
prior = pred.original.STUDY
FIELDS = (*levels.FIELDS, "named", "full", "selected_shared", "available_shared")
GROUPS = {
    "all": 500,
    "unseen": 111,
    "novel": 42,
    "missing": 116,
    "novel_missing": 30,
    "external_new": 14,
}


def evaluate(items, sig, ref, reg, options, m):
    row, control, history, check = items
    if (
        row["input"][prior] != sig[prior]
        or history["input"][prior] != sig[prior]
        or set(row["plans"]) != set(ARMS[1:])
        or check["input"][prior] != sig[prior]
        or check["input"][parent.old.STUDY] != sig[parent.old.STUDY]
    ):
        raise ValueError("Pairing mismatch")
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    truth = grade.expected(*grade.reference(ref))
    desired = ordered.counts(v[0] for v in truth.values())
    gt = annotated(target, truth=truth)
    rings_gt = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    out = {}
    target_key = reg.keys(target)
    for k, v in {"joint": control["plans"]["joint"], **row["plans"]}.items():
        z = grade.grade(v, target, truth)
        if k == "joint" and any(
            z[m] != history["results"]["joint"][m] for m in parent.FIELDS
        ):
            raise ValueError("Control drift")
        structure = {"exact": z["exact"], "sewn": z["oriented"]}
        direct = ordered.judge(v, v.get("operations"), rings_gt, desired, structure)
        modal = ordered.judge(v, v.get("mode"), rings_gt, desired, structure)
        t = (
            levels.compare(reg.keys(levels.named(v)), target_key)
            if "actions" in v
            else levels.values([False] * 7)
        )
        if any(z[j] != t[j] for j in levels.FIELDS[4:]) or (
            k == "joint" and t != check["results"]["joint"]
        ):
            raise ValueError("Graph mismatch")
        rank = (
            axis.solve(v, "operations", rings_gt["sewn"], options, m)
            if t["oriented"]
            else [0, 0]
        )
        reach.cause(*rank)
        if any(
            (rank[0] >= j) != bool(direct[field])
            for j, field in ((2, "kind"), (3, "donor"), (7, "full"))
        ):
            raise ValueError("Command mismatch")
        out[k] = {
            **t,
            "selected_shared": int(rank[0] >= 6),
            "available_shared": int(rank[1] >= 6),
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
        "external_new": check["external_new"],
        "novel_missing": bool(history["novel"] and missing),
        "results": out,
        "audit": row["audit"],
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
        for k in ("joint",):
            diff = [
                [r["results"]["balanced"][m] - r["results"][k][m] for m in FIELDS]
                for r in sub
            ]
            pairs.extend(
                {"group": g, "control": k, **s}
                for s in parent.old.intervals(sub, FIELDS, diff)
            )
    a, b = "joint", "balanced"
    gate = {
        "novel": int(t["novel", b]["incidence"] >= t["novel", a]["incidence"] + 3),
        "signed": int(t["novel", b]["oriented"] > t["novel", a]["oriented"]),
        "external": int(
            t["external_new", b]["incidence"] >= t["external_new", a]["incidence"]
        ),
        "retain": int(
            all(t["all", b][k] >= t["all", a][k] - 5 for k in ("oriented", "full"))
        ),
        "valid": int(t["all", b]["failed"] == 0),
    }
    diagnostics = []
    for g, n in GROUPS.items():
        sub = [r for r in rows if g == "all" or r[g]]
        for arm in ARMS:
            data = [r["audit"][arm] for r in sub]
            if min(r["drop"] for r in data) < 0:
                raise ValueError("Upper bound drift")
            diagnostics.append(
                {
                    "group": g,
                    "arm": arm,
                    "n": n,
                    **{
                        k + "_micro": round(sum(r[k] for r in data) / n)
                        for k in ("drop", "before", "after")
                    },
                    "decreased": sum(r["after"] < r["before"] for r in data),
                }
            )
    return {
        "edge_partition_scores.csv": list(t.values()),
        "edge_partition_pairs.csv": pairs,
        "edge_partition_bound.csv": diagnostics,
        "edge_partition_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


def run(root, paired, refs, data, archive, full, published):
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
    m = read(root / "regional_fit/all/done.json")
    options = axis.inventory(m, axis.load_fit(root, data, {"paired": cfg["paired"]}))
    reg = levels.Registry()
    tag = {
        "axis": digest(root / "axis_fit/full.json"),
        "fit": axis.FIT,
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "ordered": digest(SPEC),
        "paired": cfg["paired"],
        "refs": old["refs"],
        "archives": {
            pred.STUDY: archive,
            prior: pred.CONTROL,
            parent.old.STUDY: parent.SOURCE,
            levels.STUDY: "ece63acef2507660a80b7493d72544a7ca1311b0a18a97ecd79efac685fd9bad",
        },
        "modules": [
            digest(Path(m.__file__))
            for m in (pred, grade, store, ordered, parent.old, levels, reach)
        ],
        "helpers": signature(
            (
                "grade_typed_links",
                "audit_ordered_amounts",
                "audit_ordered_bundles",
                "fit_bundle_axis",
                "predict_bundle_axis",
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
        lambda i, items, sig: evaluate(items, sig, pop[i - 1], reg, options, m),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
