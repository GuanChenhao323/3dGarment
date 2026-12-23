"""Check ordered and anonymous seam commands on supplied unlabelled layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_ordered_instructions import annotated, match, quality, rings
from check_plan_evidence import render
from cluster_plan_rules import cluster
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort

from experiments.structure import grade_adjacent_roles as prior
from experiments.structure import predict_supplied_roles as src
from sewable.gen.stitch_program import compact

base, cap = prior.base, prior.cap
STUDY = src.STUDY + "_grade"
PRED = "f9b8e1277e164489bc26796dc4248c945714f58dee757e9925c685e89a50d397"
PRIOR = "fcde58bbd7793afe2faf14beef634306998479c747b7e91201537e6d7d90d938"
KINDS = ("seam_equal", "ease", "gather")
FIELDS = ("kind", "direction", "amount", "anon_kind", "anon_direction", "anon_amount")
ERRORS = ("unknown", "wrong_kind", "wrong_side", "wrong_value", "pass")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "source": src.protocol(features, paired),
        "parent": prior.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR],
    }


def status(q, missing):
    if q == 4:
        return "pass"
    return "unknown" if missing else ERRORS[q]


def role_kind(c):
    return KINDS[0 if c == 0 else 1 if c < 3 else 2]


def domain(obj, choices, pred):
    check = {}
    stitches = [[list(a), list(b), f] for a, b, f in obj[1]]
    for (p, q, _), idx in src.model.image.groups(stitches).items():
        for d, (j, rev) in enumerate(idx, 1):
            key = (p, q, d, stitches[j][2])
            codes = {}
            if key in choices:
                orig, medians = choices[key]
                codes = {c: src.model.image.emit(c, t, rev) for c, t in medians.items()}
                if codes[orig] != pred["ops"]["original"][j]:
                    raise ValueError("Changed original")
            for m in src.ARMS:
                op = pred["ops"][m][j]
                if (not codes and op != 0) or (codes and op not in codes.values()):
                    raise ValueError("Unsupported prediction")
            check[j] = {role_kind(c) for c in codes}
    if pred["missing"] != sorted(j for j, v in check.items() if not v):
        raise ValueError("Unknown address drift")
    return check


def evaluate(obj, gold, ops, allowed):
    pred = annotated(obj, ops=ops)
    counts = {
        k: dict.fromkeys(
            ("seams", "missing", "unsupported", *KINDS, "direction", "amount"), 0
        )
        for k in KINDS
    }
    levels = []
    for j, (a, b, _) in enumerate(obj[1]):
        p, t = pred[1][a][2], gold[1][a][2]
        z = quality(p, t)
        if z != quality(pred[1][b][2], gold[1][b][2]):
            raise ValueError("Endpoint mismatch")
        levels.append(z)
        c = counts[t[0]]
        c["seams"] += 1
        c["missing"] += int(not allowed[j])
        c["unsupported"] += int(t[0] not in allowed[j])
        c[p[0]] += 1
        c["direction"] += int(z >= 3)
        c["amount"] += int(z >= 4)
    for k, c in counts.items():
        c["present"] = int(c["seams"] > 0)
        c["errors"] = int(c[k] < c["seams"])
    q = min(levels, default=4)
    a, b = rings(pred, False), rings(gold, False)
    anon = match(a, b)
    if not 1 <= q <= anon or q != match(a, b, True, True):
        raise ValueError("Identity mismatch")
    scores = {
        k: int((anon if d >= 3 else q) >= 2 + d % 3) for d, k in enumerate(FIELDS)
    }
    missing = any(not x for x in allowed.values())
    reason = status(q, missing)
    scores.update({k: int(k == reason) for k in ERRORS})
    scores["missing"] = int(missing)
    return scores, counts, levels


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    grades = ar(root, prior.STUDY, prior.protocol(features, paired, refs), PRIOR)
    fixed = ar(root, src.reader.STUDY, src.reader.protocol(features, paired), src.FIXED)
    _, bank = src.model.train(paired, 10000)
    truth = cohort(paired, refs)
    inputs = list(src.records(paired / "geometry.val.jsonl"))
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, fixed
        y, g, b = [checked(*v, i) for v in archives]
        if (
            y["input"] != fixed[1][f]
            or g["input"][2] != y["input"]
            or set(y["ops"]) != set(src.ARMS)
        ):
            raise ValueError("Input mismatch")
        choices = src.reader.unpack(b["entries"], bank)
        ref = truth[i - 1]
        obj = cap.old.structure(json.loads(ref["geometry_text"]))
        if obj != src.structure(json.loads(src.target_of(inputs[i - 1]))):
            raise ValueError("Different graph or order")
        gold = annotated(obj, truth=cap.old.expected(*cap.old.reference(ref)))
        allowed = domain(obj, choices, y)
        scores = {}
        counts = {}
        proofs = {}
        for m in src.ARMS:
            scores[m], counts[m], proofs[m] = evaluate(obj, gold, y["ops"][m], allowed)
        yield {
            "rank": i,
            "input": [v[1][f] for v in archives],
            "scores": scores,
            "counts": counts,
            "proofs": proofs,
            **{k: g[k] for k in ("group", "novel", "unseen")},
        }


def tables(result):
    out = []
    errors = []
    pairs = []
    for tag, n in prior.upper.earlier.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        head = {"subset": tag, "n": n}
        for m in src.ARMS:
            rows = [r["scores"][m] for r in part]
            out.append(
                {**head, "method": m, **{k: sum(r[k] for r in rows) for k in rows[0]}}
            )
            for kind in KINDS:
                group = [r["counts"][m][kind] for r in part]
                errors.append(
                    {
                        **head,
                        "method": m,
                        "truth": kind,
                        **{k: sum(r[k] for r in group) for k in group[0]},
                    }
                )
        tests = [(m, k) for m in src.ARMS if m != "adjacent" for k in FIELDS]
        diff = np.array(
            [
                [r["scores"]["adjacent"][k] - r["scores"][m][k] for m, k in tests]
                for r in part
            ]
        )
        ci = cluster([r["group"] for r in part], diff)
        for (m, k), x, z in zip(tests, diff.T, ci, strict=True):
            pairs.append(
                {
                    **head,
                    "control": m,
                    "metric": k,
                    "gain": int(sum(x > 0)),
                    "loss": int(sum(x < 0)),
                    **z,
                }
            )
    return {
        "supplied_roles.csv": out,
        "supplied_roles_confusion.csv": errors,
        "supplied_roles_pairs.csv": pairs,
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
