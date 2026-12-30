"""Compare the sealed local selector and its shifted-evidence control."""

import argparse
import json
from pathlib import Path

import audit_ordered_amounts as axis
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_image_center as evaluator
from experiments.structure import neighbor_closure as closure
from experiments.structure import predict_option_lift as pred

STUDY = "grade_option_lift"
SPEC = pred.SPEC
levels, parent, ordered, grade, reach = (
    evaluator.levels,
    evaluator.parent,
    evaluator.ordered,
    evaluator.grade,
    evaluator.reach,
)
store = pred.store
prior = pred.original.STUDY
GROUPS, FIELDS = evaluator.GROUPS, evaluator.FIELDS
ARMS = ("joint", *pred.ARMS)
COVER = "3ca84ec6ffa27264f589310d2a1c705ef6b3b1edca65058abf175ccf27d84764"
require = pred.require


def evaluate(items, sig, ref, reg, options, m):
    row, control, history, check, elig = items
    require(
        row["input"][pred.votes.STUDY] == elig["input"][pred.votes.STUDY]
        and elig["input"][prior] == sig[prior]
        and set(row["plans"]) == set(row["evidence"]) == set(pred.ARMS)
    )
    aliases = dict(zip(ARMS, evaluator.ARMS, strict=True))
    mapped = {**row, "plans": {aliases[k]: v for k, v in row["plans"].items()}}
    out = evaluator.evaluate(
        [mapped, control, history, check], sig, ref, reg, options, m
    )
    require(out["novel"] == elig["novel"])
    out["results"] = {k: out["results"][alias] for k, alias in aliases.items()}
    target = grade.old.structure(json.loads(ref["geometry_text"]))
    totals = closure.cover.totals(target)
    for k, s in out["results"].items():
        v = control["plans"]["joint"] if k == "joint" else row["plans"][k]
        s["triple"] = int(
            "actions" in v and closure.cover.totals(levels.named(v)) == totals
        )
        if elig["novel"]:
            require(
                all(
                    not s[t] or elig["near"]["levels"][t]["status"] == "found"
                    for t in closure.cover.STAGES
                )
            )
        if k == "joint":
            continue
        stats = row["evidence"][k]
        source = stats.get("sources", -1)
        changed = source > 0
        require((source == -1) == bool(s["failed"]))
        if not s["failed"]:
            require(changed == (v["picks"] != control["plans"]["joint"]["picks"]))
        s.update(
            changed=int(changed),
            multi=int(source == 2),
            unseen_totals=stats.get("unseen_totals", 0),
            unseen_layout=stats.get("unseen_layout", 0),
            multi_graph=int(source == 2 and s["incidence"]),
            multi_order=int(source == 2 and s["oriented"]),
        )
    return out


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
        for k in ("joint", "shift"):
            diff = [
                [r["results"]["local"][m] - r["results"][k][m] for m in FIELDS]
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

    gate = criteria("local")
    gate["over_shift"] = int(
        t["novel", "local"]["incidence"] > t["novel", "shift"]["incidence"]
    )
    metrics = tuple(rows[0]["results"]["joint"])
    scores = [{k: r[k] for k in ("group", "arm", "n", *metrics)} for r in t.values()]
    edits = [
        {k: v for k, v in r.items() if k not in metrics or k == "failed"}
        for r in t.values()
        if r["arm"] != "joint"
    ]
    return {
        "option_lift_edits.csv": edits,
        "option_lift_scores.csv": scores,
        "option_lift_pairs.csv": pairs,
        "option_lift_gate.csv": [{**gate, "draw": int(all(gate.values()))}],
    }


def run(root, paired, refs, data, archive, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / parent.old.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or old["paired"] != cfg["paired"]
        or old["refs"] != digest(refs)
        or cfg["code"] != digest(Path(pred.__file__))
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["archives"] != {prior: pred.CONTROL, pred.votes.STUDY: pred.VOTE}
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
            closure.STUDY: COVER,
        },
        "modules": [
            digest(Path(m.__file__))
            for m in (
                pred,
                grade,
                store,
                ordered,
                parent.old,
                levels,
                reach,
                evaluator,
                closure,
                closure.cover,
            )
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
