"""Independently audit full lists and masked gather correspondence."""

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

from experiments.structure import grade_partial_vote as prev
from experiments.structure import predict_deleted_gathers as src
from experiments.structure import receiver_intervention as aligned
from sewable.gen.stitch_program import compact

base = src.base
cap = prev.cap
STUDY = src.STUDY + "_grade"
PRED = "77b80b9d59db5239c4267d1eab02f581d3576bf8612d14777f187c5b90b36cb4"
PRIOR = "cdcde11fc5621d89c8334d8d7b361a37a53a8abd19b456be8fe3e48c3f74a0ee"
FIELDS = ("exact", "kind", "direction", "amount")


def protocol(features, paired, refs):
    return {
        "code": digest(Path(__file__)),
        "pred": PRED,
        "pred_protocol": src.protocol(features, paired),
        "prior": PRIOR,
        "prior_protocol": aligned.protocol(features, paired, refs),
    }


def check_list(plan, ops, eligible, values):
    prev.check_commands(plan, ops, values, True)
    for j, (x, y) in enumerate(zip(plan["operations"], ops, strict=True)):
        if x != y and (
            j not in eligible or not x or x[0] != "gather" or x[:2] != y[:2]
        ):
            raise ValueError("Unsupported edit")


def local(ops, targets):
    errors = [abs(ops[j][2] - t) * length / t for j, t, length in targets]
    return {
        "num": len(errors),
        "hit": sum(e <= 3 for e in errors),
        "error": sum(errors),
        "present": int(bool(errors)),
        "whole": int(bool(errors) and max(errors) <= 3),
    }


def evaluate(plan, output, gold, bank, values, old, proof):
    if plan is None or output is None:
        raise ValueError("Expected first S86 output")
    labels = output["commands"]
    if labels["original"] != plan["operations"] or set(labels) != set(src.ARMS):
        raise ValueError("Reader changed")
    gather = [j for j, v in enumerate(plan["operations"]) if v and v[0] == "gather"]
    eligible = output["eligible"]
    if (
        sorted(set(eligible)) != eligible
        or not set(eligible).issubset(gather)
        or len(gather) != output["gathers"]
    ):
        raise ValueError("Eligibility drift")
    targets = []
    if old["direction"]:
        edges = aligned.assignment(plan, gold, bank)
        for k, j, _ in src.src.ordered(plan["stitches"]):
            if j in gather:
                edge = edges[k]
                kind, _, t, length = gold[1][edge[0]][2]
                if (
                    kind != "gather"
                    or [j, [list(v) for v in edge], length] not in proof["alignment"]
                ):
                    raise ValueError("Masked assignment drift")
                targets.append((j, t, length))
    target = rings(gold, False)
    raw = cap.grade.layout(plan)
    scores = {}
    for m, ops in labels.items():
        check_list(plan, ops, eligible, values)
        q = match(rings(annotated(raw, ops=ops), False), target)
        z = {k: int(q >= level) for level, k in enumerate(FIELDS, 1)}
        if any(old[k] != z[k] for k in (FIELDS if m == "original" else FIELDS[:3])):
            raise ValueError("S86 comparison changed")
        changed = sum(u != v for u, v in zip(plan["operations"], ops, strict=True))
        scores[m] = {
            **z,
            "changed": changed,
            "edited": int(bool(changed)),
            "gathers": len(gather),
            "eligible": len(eligible),
            **local(ops, targets),
        }
    return scores


def rows(features, root, paired, refs, ids):
    ar = src.beam.src.archive
    pred = ar(root, src.STUDY, src.protocol(features, paired), PRED)
    grades = ar(root, prev.STUDY, prev.protocol(features, paired, refs), aligned.PRIOR)
    checks = ar(root, aligned.STUDY, aligned.protocol(features, paired, refs), PRIOR)
    plans = ar(
        root,
        src.reader.source.STUDY,
        src.reader.source.protocol(features, paired),
        src.reader.PRED,
    )
    fixed = ar(
        root, src.reader.STUDY, src.reader.protocol(features, paired), src.ORIGINAL
    )
    bank, values = src.oracle.catalog(paired)
    truth = cohort(paired, refs)
    for i in ids:
        f = f"case_{i:03d}.json"
        archives = pred, grades, checks, plans, fixed
        y, a, z, b, c = [checked(*v, i) for v in archives]
        inputs = [plans[1][f], fixed[1][f]]
        if (
            a["input"][1:3] != inputs
            or y["input"] != inputs
            or z["input"] != [grades[1][f], *inputs]
        ):
            raise ValueError("Archive mismatch")
        choices = src.reader.unpack(c["entries"], bank)
        ref = truth[i - 1]
        gold = annotated(
            cap.old.structure(json.loads(ref["geometry_text"])),
            truth=cap.old.expected(*cap.old.reference(ref)),
        )
        scores = {}
        for p in src.PLANS:
            plan = prev.prev.prior.first(b["proposals"][p])
            scores[p] = evaluate(
                plan,
                y["outputs"][p],
                gold,
                choices,
                values,
                a["scores"][p]["original"],
                z["proofs"][p],
            )
        yield {
            "rank": i,
            "input": [x[1][f] for x in archives],
            "scores": scores,
            **{k: a[k] for k in ("group", "novel", "unseen")},
        }


def gate(a, b):
    def qualify(m):
        return (
            a[m] >= a["original"] + 5
            and a[m] > max(a["frequency"], a["shift"])
            and b[m] >= b["original"]
        )

    others = ("point", "direct", "fitted")
    return {
        "advance": int(qualify("deleted") and all(a["deleted"] > a[m] for m in others)),
        **{m: int(qualify(m)) for m in others},
    }


def tables(result):
    rows_out = []
    pairs = []
    results = {}
    for tag, n in prev.prev.prior.prev.g.TAGS.items():
        part = [r for r in result if tag == "all" or r[tag]]
        if len(part) != n:
            raise ValueError("Wrong denominator")
        for p in src.PLANS:
            h = {"subset": tag, "plan": p, "n": n}
            v = [r["scores"][p] for r in part]
            if tag == "all":
                results[p] = {m: sum(z[m]["amount"] for z in v) for m in src.ARMS}
            for m in src.ARMS:
                counts = {k: sum(z[m][k] for z in v) for k in v[0][m]}
                err = counts.pop("error")
                rows_out.append(
                    {
                        **h,
                        "method": m,
                        **counts,
                        "mean_mm": f"{err / counts['num']:.6f}"
                        if counts["num"]
                        else "NA",
                    }
                )
            tests = [(m, "original") for m in src.ARMS[1:]] + [
                ("deleted", m) for m in src.ARMS[1:] if m != "deleted"
            ]
            diff = np.array(
                [[z[m]["amount"] - z[c]["amount"] for m, c in tests] for z in v]
            )
            ci = cluster([r["group"] for r in part], diff)
            pairs.extend(
                {
                    **h,
                    "method": m,
                    "control": c,
                    "gain": int(sum(x > 0)),
                    "loss": int(sum(x < 0)),
                    **z,
                }
                for (m, c), x, z in zip(tests, diff.T, ci, strict=True)
            )
    return {
        "deleted_gathers.csv": rows_out,
        "deleted_gathers_pairs.csv": pairs,
        "deleted_gathers_gate.csv": [gate(*(results[p] for p in src.PLANS))],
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
