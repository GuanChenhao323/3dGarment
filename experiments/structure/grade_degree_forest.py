"""Grade independent sewing requirements after sealing all paired-degree layouts."""

import argparse
import json
from collections import Counter
from pathlib import Path

import audit_ordered_amounts as axis
import numpy as np
import torch
from audit_ordered_instructions import annotated, rings
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import connectivity_levels as levels
from experiments.structure import grade_command_totals as ordered
from experiments.structure import grade_graph_confidence as parent
from experiments.structure import layout_scale_reach as reach
from experiments.structure import predict_degree_forest as pred

STUDY = "grade_degree_forest"
SPEC = pred.fit.SPEC
ARMS = ("joint", *pred.ARMS)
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


def reference_cells(target, f, graph):
    names = [k[0] for k in f.search.keys if len(k) == 1]
    if set(target[0]) - set(names):
        return None
    degrees = Counter(v[0] for a, b, _ in target[1] for v in (a, b))
    states = []
    for name, values in zip(names, graph["states"], strict=True):
        d = degrees[name] if name in target[0] else -1
        if d not in values:
            return None
        states.append(values.index(d))
    return f.starts[:-1] + [
        states[a] * f.sizes[j][1] + states[b] for j, (a, b) in enumerate(f.edges)
    ]


def evaluate(items, sig, ref, reg, options, m, j, prepared, graph):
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
    _, f, bank, raw, _, _, scaled = prepared
    cells = reference_cells(target, f, graph)
    true_score = (
        {k: round(1e6 * float(w[j, cells].sum())) for k, w in scaled.items()}
        if cells is not None
        else {}
    )
    base = control["plans"]["joint"]
    starts = f.search.offsets[:-1]
    origin = starts + base["picks"]
    truth = grade.expected(*grade.reference(ref))
    desired = ordered.counts(v[0] for v in truth.values())
    gt = annotated(target, truth=truth)
    rings_gt = {k: rings(gt, k == "sewn") for k in ("exact", "sewn")}
    out = {}
    target_key = reg.keys(target)
    for k, v in {"joint": control["plans"]["joint"], **row["plans"]}.items():
        pred.dec.check(f.search, bank, v, raw[j], prepared[4][j])
        if k != "joint" and "actions" in v:
            idx = starts + v["picks"]
            w = scaled[k][j]
            bonus = float(w[f.selected(idx)].sum())
            gain = float(
                prepared[4][j, idx].sum()
                - prepared[4][j, origin].sum()
                + bonus
                - w[f.selected(origin)].sum()
            )
            pred.check(abs(v["paired"] - bonus) < 1e-6 and abs(v["gain"] - gain) < 1e-5)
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
            "changed": int("actions" in v and v["picks"] != base["picks"]),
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
        "true_score": true_score,
    }


def tables(rows):
    t = {}
    pairs = []
    evidence = []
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
        scored = [r["true_score"] for r in sub if r["true_score"]]
        for k in pred.ARMS:
            values = [r[k] for r in scored]
            delta = [r["aligned"] - r[k] for r in scored]
            evidence.append(
                {
                    "group": g,
                    "arm": k,
                    "n": n,
                    "supported": len(scored),
                    "positive": sum(x > 0 for x in values),
                    "mean_micro": round(np.mean(values)) if values else 0,
                    "median_micro": round(np.median(values)) if values else 0,
                    "higher": sum(d > 0 for d in delta),
                    "lower": sum(d < 0 for d in delta),
                    "tie": delta.count(0),
                    "delta_micro": round(np.mean(delta)) if delta else 0,
                }
            )
        for k in ("joint", "mean", "shift"):
            diff = [
                [r["results"]["aligned"][m] - r["results"][k][m] for m in FIELDS]
                for r in sub
            ]
            pairs.extend(
                {"group": g, "control": k, **s}
                for s in parent.old.intervals(sub, FIELDS, diff)
            )

    def criteria(arm):
        return {
            "novel": int(
                t["novel", arm]["incidence"] >= t["novel", "joint"]["incidence"] + 3
            ),
            "signed": int(
                t["novel", arm]["oriented"] > t["novel", "joint"]["oriented"]
            ),
            "external": int(
                t["external_new", arm]["incidence"]
                >= t["external_new", "joint"]["incidence"]
            ),
            "retain": int(
                all(
                    t["all", arm][m] >= t["all", "joint"][m] - 5
                    for m in ("oriented", "full")
                )
            ),
            "valid": int(not t["all", arm]["failed"]),
        }

    gate = criteria("aligned")
    for k in ("mean", "shift"):
        gate["over_" + k] = int(
            t["novel", "aligned"]["incidence"] > t["novel", k]["incidence"]
        )
    return {
        "degree_forest_evidence.csv": evidence,
        "degree_forest_scores.csv": list(t.values()),
        "degree_forest_pairs.csv": pairs,
        "degree_forest_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    paired,
    root,
    tower,
    cells,
    refs,
    archive,
    full,
    published,
):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.bind(root / pred.STUDY, archive)
    cfg = read(root / pred.STUDY / "protocol.json")
    prepared = pred.prepare(
        features, data, serial, plain, root, tower, cells, cfg["fit"]
    )
    pred.check(prepared[0] == cfg)
    graph = read(root / pred.fit.STUDY / "all/done.json")["graph"]
    old = read(root / parent.old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(SPEC)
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
        lambda i, items, sig: evaluate(
            items, sig, pop[i - 1], reg, options, m, i - 1, prepared, graph
        ),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*pred.fit.original.height.ARGS, "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("archive")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
