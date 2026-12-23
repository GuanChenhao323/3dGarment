"""Check staged sewing decisions on sealed predictions and supplied partners."""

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

from experiments.structure import grade_supplied_roles as old
from experiments.structure import predict_role_tree as src
from sewable.gen.stitch_program import compact

base, cap = old.base, old.cap
STUDY = src.STUDY + "_grade"
PRED = "53ef1f53c9e99a33dec6f4c669cad8436f41fe29e5247386bd402458b5b49248"
GIVEN = "19c6db415f14fa101e364c9774aa3a13da4e9086bb92c6f883d6f6b27002ec98"
PRIOR = "1e2c1db91ca4cc76e7351312cd9068d30f5bd240c41504f26b3a76a07a39d713"
FIELDS = ("kind", "direction", "amount")
SETS = (*src.PLANS, "supplied")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "autonomous": src.protocol(features, paired),
        "supplied": src.protocol(features, paired, True),
        "previous": old.protocol(features, paired, refs),
        "inputs": [PRED, GIVEN, PRIOR],
    }


def domain(obj, bank, ops):
    check = {}
    stitches = [[list(a), list(b), f] for a, b, f in obj[1]]
    if set(ops) != set(src.ARMS) or any(len(v) != len(stitches) for v in ops.values()):
        raise ValueError("Missing roles")
    for (p, q, _), idx in src.model.image.groups(stitches).items():
        for d, (j, rev) in enumerate(idx, 1):
            key = (p, q, d, stitches[j][2])
            codes = {
                c: src.model.image.emit(c, t, rev) for c, t in bank[key][1].items()
            }
            if any(v[j] not in codes.values() for v in ops.values()):
                raise ValueError("Unsupported action")
            if (
                len(
                    {
                        old.role_kind(src.model.image.role(ops[t][j], rev))
                        for t in ("type", "tree")
                    }
                )
                != 1
            ):
                raise ValueError("Kind drift")
            check[j] = {old.role_kind(c) for c in codes}
    return check


def generated(plan, ops, bank, gold, reference):
    obj = cap.grade.layout(plan)
    domain(obj, bank, ops)
    scores = {}
    target = rings(gold, False)
    for m in src.ARMS:
        q = match(rings(annotated(obj, ops=ops[m]), False), target)
        scores[m] = {k: int(q >= d) for d, k in enumerate(old.prior.FIELDS, 1)}
        if q > 0 and not reference["exact"]:
            raise ValueError("Unexpected layout hit")
        if scores[m]["exact"] != reference["exact"]:
            raise ValueError("Changed geometry")
    if any(reference[k] != v for k, v in scores["direct"].items()):
        raise ValueError("S94 mismatch")
    return scores


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    given = ar(root, src.SUPPLIED, src.protocol(features, paired, True), GIVEN)
    original = ar(
        root, src.direct.STUDY, src.direct.protocol(features, paired), src.PRED
    )
    auto = ar(
        root, old.prior.STUDY, old.prior.protocol(features, paired, refs), old.PRIOR
    )
    supplied = ar(root, old.STUDY, old.protocol(features, paired, refs), PRIOR)
    raw, bank = src.model.train(paired, 10000)
    opts = sorted({(p, src.model.untyped(v)) for p, v in raw})
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, given, original, auto, supplied
        y, z, x, a, b = [checked(*v, i) for v in archives]
        if (
            y["input"] != original[1][f]
            or a["input"][0] != y["input"]
            or z["input"] != b["input"][0]
            or b["input"][1] != auto[1][f]
        ):
            raise ValueError("Wrong archive")
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        scores = {}
        for p in src.PLANS:
            item = y["outputs"][p]
            orig = x["outputs"][x["indexes"][p][0]]
            if item["ids"] != orig["ids"]:
                raise ValueError("Rank drift")
            plan = src.model.assemble([opts[t] for t in item["ids"]], bank, False)
            keys = old.prior.addresses(plan)
            if (
                src.direct.emit(keys, orig["roles"]["adjacent"], bank)
                != item["ops"]["direct"]
            ):
                raise ValueError("Changed direct control")
            scores[p] = generated(
                plan, item["ops"], bank, gold, a["scores"][p + "_first"]["adjacent"]
            )
        allowed = domain(obj, bank, z["ops"])
        scores["supplied"] = {}
        counts = {}
        proofs = {}
        for m in src.ARMS:
            scores["supplied"][m], counts[m], proofs[m] = old.evaluate(
                obj, gold, z["ops"][m], allowed
            )
        if any(
            r["direct"] != b[k]["adjacent"]
            for r, k in (
                (scores["supplied"], "scores"),
                (counts, "counts"),
                (proofs, "proofs"),
            )
        ):
            raise ValueError("S95 mismatch")
        if any(s["type"]["kind"] != s["tree"]["kind"] for s in scores.values()):
            raise ValueError("Disconnected type score")
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "counts": counts,
            "proofs": proofs,
            **{k: b[k] for k in ("group", "novel", "unseen")},
        }


def gate(full, novel, errors):
    v = full["flat"]
    t = v["tree"]
    draw = (
        t["kind"] >= v["direct"]["kind"] + 5
        and t["amount"] >= v["direct"]["amount"] + 3
        and all(
            full[p]["tree"][k] >= full[p]["direct"][k]
            for p in src.PLANS
            for k in FIELDS[1:]
        )
        and t["kind"] > max(v[m]["kind"] for m in ("structure", "shift"))
    )

    def false_slack(m):
        return sum(errors[m, "seam_equal"][k] for k in ("ease", "gather"))

    mechanism = (
        errors["tree", "ease"]["gather"] < errors["direct", "ease"]["gather"]
        and false_slack("tree") <= false_slack("direct")
        and novel["supplied"]["tree"]["kind"] >= novel["supplied"]["direct"]["kind"]
    )
    return {"draw": int(draw), "mechanism": int(mechanism)}


def tables(result):
    out = []
    pairs = []
    errors = []
    counts = {}
    cells = {}
    for tag, n in old.prior.upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        head = {"subset": tag, "n": n}
        cells[tag] = {}
        counts[tag] = {}
        for m in src.ARMS:
            for kind in old.KINDS:
                v = [r["counts"][m][kind] for r in part]
                cell = {k: sum(x[k] for x in v) for k in v[0]}
                counts[tag][m, kind] = cell
                errors.append({**head, "method": m, "truth": kind, **cell})
        for p in SETS:
            cells[tag][p] = {}
            for m in src.ARMS:
                v = [r["scores"][p][m] for r in part]
                cell = {k: sum(x[k] for x in v) for k in FIELDS}
                for k in FIELDS:
                    cell["anon_" + k] = sum(x.get("anon_" + k, x[k]) for x in v)
                cells[tag][p][m] = cell
                out.append({**head, "layout": p, "method": m, **cell})
            tests = [(m, k) for m in src.ARMS if m != "tree" for k in FIELDS]
            diff = np.array(
                [
                    [r["scores"][p]["tree"][k] - r["scores"][p][m][k] for m, k in tests]
                    for r in part
                ]
            )
            ci = cluster([r["group"] for r in part], diff)
            for (m, k), x, z in zip(tests, diff.T, ci, strict=True):
                pairs.append(
                    {
                        **head,
                        "layout": p,
                        "control": m,
                        "metric": k,
                        "gain": int(sum(x > 0)),
                        "loss": int(sum(x < 0)),
                        **z,
                    }
                )
    return {
        "role_tree.csv": out,
        "role_tree_pairs.csv": pairs,
        "role_tree_confusion.csv": errors,
        "role_tree_gate.csv": [gate(cells["all"], cells["novel"], counts["novel"])],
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
