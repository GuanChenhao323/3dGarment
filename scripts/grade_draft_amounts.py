"""Measure how amount substitutions change recovery with frozen roles and stitch correspondence."""

import argparse
import json
from pathlib import Path

import numpy as np
from bound_paired_assignments import LOOK
from compare_vertex_transfer import inputs
from compose_draft_amounts import POLICIES
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from summarize_visual_mates import interval

FIELDS = (
    "complete",
    "match",
    "full_side",
    "full_rule",
    "correct",
    "ease",
    "gather",
    "other",
    "changed",
)


def evaluate(d, old, prior, arm, labels, text):
    status = d["status"]
    out = {}
    controls = prior["results"][arm][1]
    for k in POLICIES:
        z = dict.fromkeys(FIELDS, 0)
        if status != "rejected":
            ops = d["candidates"][k]
            base = d["candidates"]["reader"]
            acc = score(
                labels, json.loads(text)["stitches"], ops, old["proof"][arm]["initial"]
            )
            a = acc["all"]
            z.update(
                {key: a[key] for key in ("complete", "match", "full_side", "full_rule")}
            )
            z.update(
                correct=a["three"],
                ease=acc["ease"]["three"],
                gather=acc["gather"]["three"],
                other=acc["other_gather"]["three"],
                changed=sum(x != y for x, y in zip(ops, base, strict=True)),
            )
            if k != "procedure" and any(
                x[:3] != y[:3] for x, y in zip(ops, base, strict=True)
            ):
                raise ValueError("Changed role")
        if k in ("procedure", "reader"):
            prev = controls[
                "program" if k == "reader" and status == "ok" else "procedure"
            ]
            if any(
                z[key] != prev[key]
                for key in (
                    "match",
                    "complete",
                    "full_side",
                    "full_rule",
                    "correct",
                    "gather",
                    "other",
                )
            ):
                raise ValueError("Reader drift")
        out[arm + "_" + k] = z
    return out


def tables(rows):
    result = []
    pairs = []
    for k in rows[0]:
        totals = {key: sum(r[k][key] for r in rows) for key in FIELDS}
        result.append(dict(support="all", method=k, n=len(rows), **totals))
    for arm in ARMS:
        for k in ("ease", "floor", "median", "mixed"):
            for b in ("reader", "procedure"):
                a = arm + "_" + k
                c = arm + "_" + b
                d = np.array([[r[a]["full_rule"] - r[c]["full_rule"]] for r in rows])
                pairs.append(effect("all", a, c, "full_rule", d[:, 0], interval(d)[0]))
    return {"scores.csv": result, "pairs.csv": pairs}


def run(validation, refs, lookup, head, first):
    part = "first" if first else "all"
    out = head / "mix_grade"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Wrong study")
    meta, mf = inputs(head / "mix", "all", "compose_draft_amounts")
    pm, pf = inputs(head / "grade", "all", "grade_draft_edges")
    _, lf = inputs(lookup, "all", "grade_stitch_addresses")
    if meta["head"] != pm["head"] or pm["refs"] != digest(refs) or pm["lookup"] != LOOK:
        raise ValueError("Different development inputs")
    data, text = predictions(validation)
    cases = data["cases"][112 : 120 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "mix": digest(head / "mix/all/done.json"),
            "grade": digest(head / "grade/all/done.json"),
            "lookup": LOOK,
            "helpers": signature(
                (
                    "compose_draft_amounts",
                    "grade_draft_edges",
                    "paired_controls",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "select_by_draft",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    files = {}
    rows = []
    pilot = None if first else inputs(out, "first", "grade_draft_amounts")[1]
    for case in cases:
        i = case["rank"]
        name = f"case_{i:03d}.json"
        d = checked(head / "mix", mf, i)
        prev = checked(head / "grade", pf, i)
        old = checked(lookup, lf, i)
        if (
            d["input"] != prev["input"]
            or prev["grade"] != lf[name]
            or d["old"] != old["input"]
        ):
            raise ValueError("Mixed rows")
        labels = expected(*reference(truth[case["garment_id"]]))
        result = {}
        for a in ARMS:
            result.update(evaluate(d["mixes"][a], old, prev, a, labels, text[a][i - 1]))
        obj = {
            "rank": i,
            "source": h,
            "input": mf[name],
            "grade": pf[name],
            "results": result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != obj:
            raise ValueError("Pilot drift")
        record_json(out / name, obj)
        files[name] = digest(out / name)
        rows.append(result)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
