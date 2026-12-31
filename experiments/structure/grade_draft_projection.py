"""Track independent projection and numerical support through role transitions."""

import argparse
import json
from pathlib import Path

import numpy as np
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import grade_draft_roles as discrete
from experiments.structure import grade_height_programs as base
from experiments.structure import grade_receiver_joint_choice as ceiling
from experiments.structure import project_draft_roles as pred
from experiments.structure import receiver_joint_choice as reader
from sewable.gen.stitch_program import compact, expand

store = pred.store
audit = base.audit
STUDY = "grade_draft_projection"
CONTROL = "e0c8d4dbcc17e9202f98049318f3b197a9edeedefa334137fd42cc6af8472073"
CONTROLS = ("predicted", "mode", "equal", "raw")
ARMS = (*pred.ARMS, *CONTROLS)


ARCHIVES = {
    pred.STUDY: "7a8ae1c1f8e19e4edab56e5262640b3e82793183d60eece0481492cd9ef6f82c",
    **pred.archive.INPUTS,
    base.STUDY: CONTROL,
    "height_grade": base.STRUCTURE,
    discrete.STUDY: "a49a5d7decb0f50cee471781166b7f9c7f47d393d5242e65a587dead36062c23",
    pred.pred.STUDY: pred.ARCHIVES[pred.pred.STUDY],
}


def grade(items, sig, ref):
    new, source, raw, hist, top = items
    if (
        any(
            new["input"][k] != sig[k] or hist["input"][k] != sig[k]
            for k in pred.archive.INPUTS
        )
        or hist["input"]["height_grade"] != sig["height_grade"]
        or hist["group"] != top["group"]
    ):
        raise ValueError("Mismatched controls")
    _, entry = pred.archive.source([source, raw], sig)
    scores = hist["scores"]["height"].copy()
    result = {k: hist[k] for k in ("group", "unseen", "novel")}
    result.update(
        scores=scores, fallback=new.get("fallback", 0), computed=new.get("computed", 0)
    )
    if entry is None or entry["drawing"]["status"] != "ok":
        if not new.get("rejection") or not scores["raw"]["generation_rejected"]:
            raise ValueError("Missing failure")
        scores.update(dict.fromkeys(pred.ARMS, scores["raw"]))
        return result
    d = entry["drawing"]
    obj = d["geometry"]
    structure = top["outputs"]["height"]
    exact = structure["exact"]
    known = {}
    proof = {}
    for k, a in (
        ("predicted", "height_predicted"),
        ("mode", "height_mode"),
        ("equal", "equal"),
    ):
        known[compact([entry["rules"][a], entry["solutions"][a]])] = k
    ready = False
    for arm in pred.ARMS:
        choices = new["rules"][arm]
        sol = new["solutions"][arm]
        key = compact([choices, sol])
        if key in known:
            owner = known[key]
            scores[arm] = scores[owner]
            proof[arm] = {"reused": owner}
            continue
        if not ready:
            truth = audit.reference(ref)
            initial, tr, p = audit.initial(d, *truth, None)
            if compact(tr) != compact(
                hist["proof"][raw["owners"]["height"]]["initial"]
            ):
                raise ValueError("Changed match")
            trace = audit.as_trace(tr)
            ctx = audit.mapping_of(p, ref, trace)
            issues = audit.failures(p)
            target = audit.expected(*truth)
            ready = True
        geo, q, proof[arm] = audit.geometry(p, ctx, trace, initial, issues, sol, exact)
        z = audit.program(
            q, geo, expand(obj, choices), target, obj["stitches"], trace, exact
        )
        z.update(base.decompose(z, structure))
        if (
            z["peak_um"] > 10000
            or z["joint"] != z["verified"] * z["full_rule"] * z["self_pass"]
        ):
            raise ValueError("Projection or score violation")
        scores[arm] = z
        known[key] = arm
    return {**result, "proof": proof}


def process(s, m, menus, items, sig, ref):
    new, h, _, _, _, disc, v = items
    if (
        disc["input"][pred.pred.STUDY] != sig[pred.pred.STUDY]
        or new["input"] != {k: sig[k] for k in pred.ARCHIVES}
        or any(new["rules"][k] != v["commands"][k] for k in pred.ARMS)
    ):
        raise ValueError("Wrong proposal")
    result = grade(items[:5], sig, ref)
    if any(result[k] != disc[k] for k in ("group", "unseen", "novel")):
        raise ValueError("Different group")
    tgt = ceiling.prior.annotated(
        discrete.base.old.structure(json.loads(ref["geometry_text"])),
        truth=audit.expected(*audit.reference(ref)),
    )
    support = {}
    for k in ("height", *pred.ARMS):
        p = {**h["plans"]["height"], "operations": v["commands"][k]}
        local = reader.variable(s, m["bank"], menus, p)
        z = disc["scores"][k]
        orig = {
            t: disc[t] + sum(z[prefix + q] for q in ("type", "donor", "program"))
            for t, prefix in (("signed", ""), ("exact", "exact_"))
        }
        b = ceiling.limits(p, local, tgt, {"values": orig})
        if b["signed"] < z["program"] or b["exact"] < z["exact_program"]:
            raise ValueError("Lost median")
        support[k] = {**b, "program": z["program"], "exact_program": z["exact_program"]}
    return {**result, "support": support, "novel_signed": disc["novel_signed"]}


def transitions(g, seq):
    for k in pred.ARMS:
        for name, x, y in (
            ("gain", 0, 1),
            ("loss", 1, 0),
            ("both", 1, 1),
            ("neither", 0, 0),
        ):
            sub = [
                r
                for r in seq
                if r["support"]["height"]["signed_donor"] == x
                and r["support"][k]["signed_donor"] == y
            ]
            row = {"group": g, "arm": k, "status": name, "n": len(sub)}
            for arm, prefix, j in (("height", "old_", "predicted"), (k, "", "" + k)):
                for v in ("program", "signed", "exact_program", "exact", "exact_donor"):
                    row[prefix + v] = sum(r["support"][arm][v] for r in sub)
                for v in ("joint", "verified", "t2", "full_rule", "self_pass"):
                    row[prefix + v] = sum(r["scores"][j][v] for r in sub)
            for v in ("joint", "verified", "t2"):
                d = [r["scores"][k][v] - r["scores"]["predicted"][v] for r in sub]
                row[v + "_gain"] = d.count(1)
                row[v + "_loss"] = d.count(-1)
            yield row


def tables(rows):
    totals = {}
    pairs = []
    extra = []
    changes = []
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42), ("novel_signed", 6)):
        seq = [r for r in rows if g == "all" or r[g]]
        if len(seq) != n:
            raise ValueError("Population")
        changes.extend(transitions(g, seq))
        extra.append(
            {
                "group": g,
                "n": n,
                **{k: sum(r[k] for r in seq) for k in ("fallback", "computed")},
            }
        )
        for k in ARMS:
            v = [r["scores"][k] for r in seq]
            sums = {m: sum(z[m] for z in v) for m in v[0]}
            sums.update(
                iou_sum=sums["iou_ppm"],
                f1_sum=sums["f1_ppm"],
                peak_um=max(z["peak_um"] for z in v),
            )
            for m in ("iou_ppm", "f1_ppm", "cd_um"):
                sums[m] = round(sums[m] / n)
            if k == "raw":
                sums = {
                    m: v
                    for m, v in sums.items()
                    if m in (*audit.FIELDS, "peak_um", "iou_sum", "f1_sum")
                }
                sums = {
                    m: sums.get(m, 0)
                    for m in totals[g, pred.ARMS[0]]
                    if m not in ("group", "arm", "n")
                }
            totals[g, k] = {"group": g, "arm": k, "n": n, **sums}
        if g == "novel_signed":
            continue
        for arm in pred.ARMS:
            for control in (*CONTROLS, *[k for k in pred.ARMS if k != arm]):
                keys = [
                    m
                    for m in base.METRICS
                    if control != "raw" or m not in ("full_rule", "self_pass", "joint")
                ]
                delta = np.array(
                    [
                        [r["scores"][arm][m] - r["scores"][control][m] for m in keys]
                        for r in seq
                    ],
                    dtype=float,
                )
                for j, m in enumerate(keys):
                    if m.endswith("_ppm"):
                        delta[:, j] /= 1e6
                stats = cluster([r["group"] for r in seq], delta)
                for m, d, q in zip(keys, delta.T, stats, strict=True):
                    pairs.append(
                        {
                            "group": g,
                            "arm": arm,
                            "control": control,
                            "metric": m,
                            "higher": int(sum(d > 0)),
                            "lower": int(sum(d < 0)),
                            "groups": q["groups"],
                            "delta": q["delta_ppm"],
                            "lo": q["lo_ppm"],
                            "hi": q["hi_ppm"],
                        }
                    )

    return {
        "draft_projection_scores.csv": list(totals.values()),
        "draft_projection_pairs.csv": pairs,
        "draft_projection_transitions.csv": changes,
        "draft_projection_cost.csv": extra,
    }


def run(root, paired, refs, full, published):
    cfg = read(root / pred.STUDY / "protocol.json")
    old = read(root / base.STUDY / "protocol.json")
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != old["paired"]
        or old["refs"] != digest(refs)
        or cfg["spec"] != digest(pred.SPEC)
        or cfg["code"] != digest(Path(pred.__file__))
        or old["code"] != digest(Path(base.__file__))
    ):
        raise ValueError("Changed sources")
    path = root / "regional_fit/all/done.json"
    file = root / reader.training.STUDY / "dictionary.json"
    if digest(path) != reader.old.BANK or digest(file) != reader.DICTIONARY:
        raise ValueError("Changed dictionary")
    m = read(path)
    s = reader.old.pred.decoder(m)
    menus = read(file)["books"]["minimax"]
    tag = {
        "bank": reader.old.BANK,
        "dictionary": reader.DICTIONARY,
        "code": digest(Path(__file__)),
        "spec": cfg["spec"],
        "refs": old["refs"],
        "paired": cfg["paired"],
        "archives": ARCHIVES,
        "modules": [
            digest(Path(x.__file__))
            for x in (
                pred,
                base,
                store,
                reader,
                discrete,
                ceiling,
                ceiling.prior,
                pred.archive,
            )
        ],
        "helpers": signature(
            (
                "grade_neutral_joint",
                "cluster_plan_rules",
                "score_stitch_vertex",
                "score_rule_recovery",
                "score_coupled_images",
                "run_free_boundary",
                "solve_local_seam_graph",
                "guard_cut_geometry",
            )
        ),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = base.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: process(s, m, menus, items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)

    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
