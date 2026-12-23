"""Grade sealed command lists on fixed cyclic predictions and check their address ceiling."""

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

from experiments.structure import grade_bank_readout as prev
from experiments.structure import predict_partial_vote as src
from sewable.gen.stitch_program import compact

base = src.base
cap = prev.cap
STUDY = src.STUDY + "_grade"
PRED = "d1d518bf4cf2193a30a2a84e97214c03e55b39dea787c3720dcb923d3d4ca7f7"
PRIOR = "1020c7fa74ff327f1ec95f9af2e37c151472d5b872737657d80c4310132d1285"
FIELDS = ("exact", "kind", "direction", "amount")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "reader": src.protocol(features, paired),
        "grade": prev.protocol(features, paired, refs),
        "inputs": [PRED, PRIOR, prev.PRIOR],
    }


def check_commands(plan, ops, values, restricted):
    if len(ops) != len(plan["stitches"]):
        raise ValueError("Truncated list")
    for key, j, rev in src.ordered(plan["stitches"]):
        c = src.model.image.role(ops[j], rev)
        item = ops[j][2] if ops[j] else 0.0
        if c not in values[key] or item not in values[key][c]:
            raise ValueError("Unsupported action")
        if restricted and c != src.model.image.role(plan["operations"][j], rev):
            raise ValueError("Changed fixed role")


def evaluate(plan, output, gold, values, bank, baseline):
    if plan is None:
        if output is not None:
            raise ValueError("Invented plan")
        return {
            m: {**dict.fromkeys(FIELDS, 0), "changed": 0, "empty": 1, "cap": 0}
            for m in src.ARMS
        }, None
    labels = output["commands"]
    if labels["original"] != plan["operations"] or set(labels) != set(src.ARMS):
        raise ValueError("Wrong control")
    raw = cap.grade.layout(plan)
    target = rings(gold, False)
    scores = {}
    for m, commands in labels.items():
        check_commands(plan, commands, values, m == "numbers")
        q = match(rings(annotated(raw, ops=commands), False), target)
        scores[m] = {
            **{k: int(q >= v) for v, k in enumerate(FIELDS, 1)},
            "changed": int(commands != plan["operations"]),
            "empty": 0,
            "cap": output["proof"].get(m, {}).get("cap", 0),
        }
    old = scores["original"]
    if any(old[k] != baseline["first_" + k] for k in ("exact", "direction", "amount")):
        raise ValueError("S84 drift")
    if any(r["exact"] != old["exact"] for r in scores.values()):
        raise ValueError("Changed layout")
    if any(scores["numbers"][k] != old[k] for k in FIELDS[:3]):
        raise ValueError("Changed role")
    if not old["exact"]:
        return scores, None
    local = prev.prior.prev.panels(plan)
    limits, _ = src.oracle.audit(gold, cap.index(local, False), bank, values)
    if any(
        limits[k] != old[t]
        for k, t in zip(("shape", "kind", "direction", "fixed"), FIELDS, strict=True)
    ):
        raise ValueError("Plateau check changed")
    if (
        max(z["amount"] for z in scores.values()) > limits["both"]
        or scores["numbers"]["amount"] > limits["values"]
    ):
        raise ValueError("Outside original plan support")
    return scores, limits


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    plans = ar(
        root,
        src.reader.source.STUDY,
        src.reader.source.protocol(features, paired),
        src.reader.PRED,
    )
    fixed = ar(
        root, src.reader.STUDY, src.reader.protocol(features, paired), src.ORIGINAL
    )
    grades = ar(
        root, prev.prior.STUDY, prev.prior.protocol(features, paired, refs), prev.PRIOR
    )
    upper = ar(root, prev.STUDY, prev.protocol(features, paired, refs), PRIOR)
    bank, values = src.oracle.catalog(paired)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, plans, fixed, grades, upper
        a, b, c, d, e = [checked(*v, i) for v in archives]
        if (
            a["input"] != [plans[1][f], fixed[1][f]]
            or d["input"][0] != plans[1][f]
            or e["input"] != [fixed[1][f], d["input"][1], grades[1][f]]
        ):
            raise ValueError("Wrong source")
        choices = src.reader.unpack(c["entries"], bank)
        ref = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(ref["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(ref)),
        )
        scores = {}
        stats = {}
        ceilings = {}
        for p in src.PLANS:
            plan = prev.prior.first(b["proposals"][p])
            y = a["outputs"][p]
            scores[p], ceiling = evaluate(
                plan, y, gold, values, choices, d["scores"][p]
            )
            ceilings[p] = ceiling
            if ceiling and any(
                v > e["scores"][p.split("_")[0]][k] for k, v in ceiling.items()
            ):
                raise ValueError("Outside proposal support")
            if y is None:
                stats[p] = None
            else:
                proof = y["proof"]
                v = proof["votes"]
                stats[p] = {
                    "joint_improved": int(v["joint"]["joint"] > v["marginal"]["joint"]),
                    "hits_lost": int(v["joint"]["hits"] < v["marginal"]["hits"]),
                    "different": int(
                        y["commands"]["joint"] != y["commands"]["marginal"]
                    ),
                    "complete": sum(
                        s == len(plan["stitches"]) for s in proof["joint"]["shared"]
                    ),
                    "charts": len(proof["joint"]["ids"]),
                }
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "scores": scores,
            "training": stats,
            "ceiling": ceilings,
            **{k: d[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    j = a["joint"]
    return int(
        j["amount"] >= a["original"]["amount"] + 5
        and j["direction"] >= a["original"]["direction"]
        and all(
            j["amount"] > a[m]["amount"]
            for m in ("marginal", "numbers", "shift", "structure")
        )
        and b["joint"]["amount"] >= b["original"]["amount"]
        and not any(r["cap"] for t in (a, b) for r in t.values())
    )


def tables(result):
    out = []
    pairs = []
    evidence = []
    cells = {}
    for tag, n in prev.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        cells[tag] = {}
        for p in src.PLANS:
            h = {"subset": tag, "plan": p, "n": n}
            cells[tag][p] = {}
            for m in src.ARMS:
                v = [r["scores"][p][m] for r in part]
                z = {**h, "method": m, **{k: sum(x[k] for x in v) for k in v[0]}}
                cells[tag][p][m] = z
                out.append(z)
            tests = [(m, k) for m in src.ARMS if m != "joint" for k in FIELDS[1:]]
            a = [r["scores"][p] for r in part]
            diff = np.array([[x["joint"][k] - x[m][k] for m, k in tests] for x in a])
            ci = cluster([r["group"] for r in part], diff)
            pairs.extend(
                {
                    **h,
                    "control": m,
                    "metric": k,
                    "gain": int(sum(x > 0)),
                    "loss": int(sum(x < 0)),
                    **z,
                }
                for (m, k), x, z in zip(tests, diff.T, ci, strict=True)
            )
            train = [r["training"][p] for r in part if r["training"][p]]
            ceilings = [r["ceiling"][p] for r in part if r["ceiling"][p]]
            evidence.append(
                {
                    **h,
                    **{k: sum(t[k] for t in train) for k in train[0]},
                    **{k: sum(x[k] == 1 for x in ceilings) for k in src.oracle.LEVEL},
                    "union_amount": sum(
                        max(v["amount"] for v in z.values()) for z in a
                    ),
                }
            )
    return {
        "partial_vote.csv": out,
        "partial_vote_pairs.csv": pairs,
        "partial_vote_support.csv": evidence,
        "partial_vote_gate.csv": [
            {"advance": gate(*(cells["all"][p] for p in src.PLANS))}
        ],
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
