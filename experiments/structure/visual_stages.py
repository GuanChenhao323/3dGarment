"""Locate the gains from whole-model selection and isolate numerical ceilings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_visual_cross as src
from sewable.gen.stitch_program import compact

base, cap = src.base, src.cap
STUDY = src.STUDY + "_stages"
SPEC = Path("docs/visual-stages.md")
PRIOR = "8387039f50b45f9765f50f8bfca9936568dc26bc823d7eb15469916fab14d84d"
ARMS = src.ALIGNED
ORDER = tuple((p, p) for p in ARMS) + tuple(
    (p, m) for p in ARMS for m in ARMS if p != m
)
REF = ORDER[0]
MODES = ("original", "gather", "ease", "both")
FAIL = ("graph", "exact", "kind", "direction", "amount")
CATEGORY = ("layout", "reader", "either", "joint")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": src.protocol(features, paired, refs),
        "receipt": PRIOR,
    }


def classify(grades):
    hits = [key for key in ORDER if grades[key]["amount"]]
    if not hits or REF in hits:
        return None
    left = any(m == "mean" for p, m in hits)
    right = any(p == "mean" for p, m in hits)
    stage = next(k for k in FAIL if not grades[REF][k])
    category = (
        "either"
        if left and right
        else "layout"
        if left
        else "reader"
        if right
        else "joint"
    )
    return {
        "stage": stage,
        "category": category,
        "only_one": int(sum(p == m for p, m in hits) == 1),
        "no_diagonal": int(all(p != m for p, m in hits)),
    }


def pick(grades, metric):
    return next((pair for pair in ORDER if grades[pair][metric]), REF)


def targets(gold):
    sizes, links = gold
    out = {}
    for mode in MODES:
        changed = {}
        for edge, (peer, flip, (kind, donor, value, length)) in links.items():
            relax = kind != "seam_equal" and mode in (kind, "both")
            changed[edge] = (peer, flip, (kind, donor, value, 0.0 if relax else length))
        out[mode] = rings((sizes, changed), False)
    return out


def evaluate(raw, ops, truth):
    pred = rings(annotated(raw, ops=ops), False)
    q = match(pred, truth["original"])
    if q < 3:
        return dict.fromkeys(MODES, 0)
    result = {
        k: int(match(pred, v) == 4) if k != "original" else int(q == 4)
        for k, v in truth.items()
    }
    if result["original"] > min(result["gather"], result["ease"]) or not result["both"]:
        raise ValueError("Nonmonotone relaxation")
    return result


def assess(y, g, opts, bank, truth):
    grades = {(p, m): g["scores"][p][m] for p, m in ORDER}
    results = {}
    cache = {}
    for p in ARMS:
        item = y["outputs"][p]
        ids = tuple(item["ids"])
        raw = (
            cap.grade.layout(
                src.src.model.assemble([opts[t] for t in ids], bank, False)
            )
            if ids
            else None
        )
        for m in ARMS:
            ops = item["ops"][m]
            key = ids, compact(ops)
            if key not in cache:
                cache[key] = (
                    evaluate(raw, ops, truth)
                    if raw is not None
                    else dict.fromkeys(MODES, 0)
                )
            z = cache[key]
            if (
                z["original"] != grades[p, m]["amount"]
                or z["both"] != grades[p, m]["direction"]
            ):
                raise ValueError("S98 mismatch")
            results[p, m] = z
    subsets = {
        "baseline": [REF],
        "own": ORDER[: len(ARMS)],
        "cross": ORDER,
        "layout": [k for k in ORDER if k[1] == "mean"],
        "reader": [k for k in ORDER if k[0] == "mean"],
    }
    scores = {}
    for name, keys in subsets.items():
        scores[name] = {mode: max(results[k][mode] for k in keys) for mode in MODES}
        if name != "baseline" and any(
            g["limits"][name + "_" + col] != max(grades[k][col] for k in keys)
            for col in FAIL[2:]
        ):
            raise ValueError("Incorrect oracle")
    select = {f: pick(grades, f) for f in FAIL}
    picked = {f: grades[k]["amount"] for f, k in select.items()}
    if picked["amount"] != scores["cross"]["original"]:
        raise ValueError("Invalid numerical choice")
    proof = [{"pair": list(pair), "scores": results[pair]} for pair in ORDER]
    return {
        "scores": scores,
        "proof": proof,
        "extra": classify(grades),
        "picked": picked,
        "select": select,
    }


def rows(features, root, paired, refs, ids):
    pred = src.archive(root, src.src, src.PRED)
    grades = src.archive(root, src, PRIOR)
    raw, bank = src.src.model.train(paired, 10000)
    opts = sorted({(p, src.src.model.untyped(v)) for p, v in raw})
    cohort_rows = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        y, g = checked(*pred, i), checked(*grades, i)
        if g["input"][0] != pred[1][f]:
            raise ValueError("Wrong proposal archive")
        r = cohort_rows[i - 1]
        obj = cap.old.structure(json.loads(r["geometry_text"]))
        truth = targets(annotated(obj, truth=cap.old.expected(*cap.old.reference(r))))
        yield {
            "rank": i,
            "input": [pred[1][f], grades[1][f]],
            **assess(y, g, opts, bank, truth),
            **{k: g[k] for k in ("group", "unseen", "novel")},
        }


def error(z):
    if z["original"]:
        return "success"
    if not z["both"]:
        return "earlier"
    if z["ease"] and z["gather"]:
        return "either"
    return "ease_only" if z["ease"] else "gather_only" if z["gather"] else "joint"


def tables(result):
    out = []
    extra = []
    selections = []
    pairs = []
    for tag, n in src.old.old.prior.upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        head = {"subset": tag, "n": n}
        for name in part[0]["scores"]:
            v = [r["scores"][name] for r in part]
            out.append(
                {
                    **head,
                    "set": name,
                    **{m: sum(z[m] for z in v) for m in MODES},
                    **{
                        c: sum(error(z) == c for z in v)
                        for c in (
                            "earlier",
                            "either",
                            "ease_only",
                            "gather_only",
                            "joint",
                        )
                    },
                }
            )
        gain = [r for r in part if r["extra"] is not None]
        for stage in ("any", *FAIL):
            for c in ("any", *CATEGORY):
                rows = [
                    r
                    for r in gain
                    if (stage == "any" or r["extra"]["stage"] == stage)
                    and (c == "any" or r["extra"]["category"] == c)
                ]
                extra.append(
                    {
                        **head,
                        "first": stage,
                        "category": c,
                        "hits": len(rows),
                        "groups": len({r["group"] for r in rows}),
                        **{
                            k: sum(r["extra"][k] for r in rows)
                            for k in ("only_one", "no_diagonal")
                        },
                    }
                )
        selections.append(
            {**head, **{k: sum(r["picked"][k] for r in part) for k in FAIL}}
        )
        tests = [
            (s, m)
            for s in part[0]["scores"]
            for m in MODES
            if (s, m) != ("baseline", "original")
        ]
        diff = np.array(
            [
                [
                    r["scores"][s][m] - r["scores"]["baseline"]["original"]
                    for s, m in tests
                ]
                for r in part
            ]
        )
        ci = cluster([r["group"] for r in part], diff)
        if np.any(diff < 0):
            raise ValueError("Lost baseline")
        for (s, m), x, z in zip(tests, diff.T, ci, strict=True):
            pairs.append({**head, "set": s, "relaxed": m, "gain": int(sum(x)), **z})
    return {
        "visual_stages.csv": out,
        "visual_stages_extra.csv": extra,
        "visual_stages_selected.csv": selections,
        "visual_stages_pairs.csv": pairs,
    }


def run(features, root, paired, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired, refs)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    result = []
    files = {}
    for i, r in zip(ids, rows(features, root, paired, refs, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        result.append(r)
        if i % 50 == 0:
            print(i, flush=True)
    if not any(r["scores"] for r in result):
        raise ValueError("No parent")
    reports = {} if first else tables(result)
    if not published:
        finish(out, part, files, reports)
    for name, table in reports.items():
        if render(table) != (out / part / name).read_bytes() or (
            published and render(table) != Path("reports", name).read_bytes()
        ):
            raise ValueError("Report drift")
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
