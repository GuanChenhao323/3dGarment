"""Compare instruction recovery on sealed free drafts before spending any solver budget."""

import argparse
import json
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW, LOOK
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from read_draft_edges import ALL
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from summarize_visual_mates import interval
from trace_paired_policy_disagreement import operations

from sewable.gen.stitch_program import expand

FIELDS = (
    "rejected",
    "unknown_slot",
    "unsupported",
    "abstain",
    "complete",
    "match",
    "kind",
    "side",
    "correct",
    "gather",
    "other",
    "full_side",
    "full_rule",
)
STRATA = ("all", "supported", "unsupported")


def evaluate(arm, text, old, drawing, draft, labels):
    methods = (*ALL, "procedure") + (("emitted",) if arm == "program" else ())
    results = {k: dict.fromkeys(FIELDS, 0) for k in methods}
    status = draft["status"]
    tag = "supported" if status == "ok" else "unsupported"
    base = old["results"][arm + "_procedure"]
    if (status == "rejected") != bool(base["generation_rejected"]):
        raise ValueError("Wrong rejection")
    if status == "rejected":
        for r in results.values():
            r["rejected"] = 1
        return tag, results
    g = json.loads(text)
    g.pop("relations", None)
    links = old["proof"][arm]["initial"]
    for k, r in results.items():
        if k in ALL:
            skip = status != "ok"
            r["abstain"] = int(skip)
            ops = [] if skip else expand(g, draft["codes"][k])
        else:
            ops = operations(drawing, k)
        if status != "ok":
            r[status] = 1
        if not r["abstain"] and len(ops) != len(g["stitches"]):
            raise ValueError("Incomplete requests")
        metrics = score(labels, g["stitches"], ops, links)
        a = metrics["all"]
        r.update(
            {
                key: a[key]
                for key in (
                    "complete",
                    "match",
                    "kind",
                    "side",
                    "full_rule",
                    "full_side",
                )
            }
        )
        r.update(
            correct=a["three"],
            gather=metrics["gather"]["three"],
            other=metrics["other_gather"]["three"],
        )
        if r["match"] != base["matched"] or r["complete"] != base["complete"]:
            raise ValueError("Unexpected correspondence")
        if k not in ALL:
            prev = old["results"][arm + "_" + k]
            if any(
                r[f] != prev[f]
                for f in ("kind", "side", "correct", "gather", "other", "full_rule")
            ):
                raise ValueError("Changed control")
    return tag, results


def tables(rows):
    scores = []
    pairs = []
    for arm in ARMS:
        for tag in STRATA:
            g = [r[arm][1] for r in rows if tag == "all" or r[arm][0] == tag]
            if not g:
                continue
            for k in g[0]:
                v = {key: sum(r[k][key] for r in g) for key in FIELDS}
                scores.append(dict(support=tag, method=arm + "_" + k, n=len(g), **v))
                if k != "program":
                    d = np.array(
                        [
                            [
                                r["program"][key] - r[k][key]
                                for key in ("full_rule", "full_side")
                            ]
                            for r in g
                        ]
                    )
                    for field, col, ci in zip(
                        ("full_rule", "full_side"), d.T, interval(d), strict=True
                    ):
                        pairs.append(
                            effect(tag, arm + "_program", arm + "_" + k, field, col, ci)
                        )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(validation, draw, lookup, refs, head, first):
    part = "first" if first else "all"
    out = head / "grade"
    if not head.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Development only")
    _, hf = inputs(head, "all", "read_draft_edges")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    lm, lf = inputs(lookup, "all", "grade_stitch_addresses")
    if lm["refs"] != digest(refs) or lm["draw"] != digest(draw / "protocol.json"):
        raise ValueError("Scoring inputs differ")
    data, text = predictions(validation)
    cases = data["cases"][112 : 120 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "head": digest(head / "all/done.json"),
            "refs": digest(refs),
            "lookup": LOOK,
            "draw": DRAW,
            "helpers": signature(
                (
                    "select_by_draft",
                    "read_draft_edges",
                    "paired_controls",
                    "score_rule_recovery",
                    "score_stitch_program",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "trace_paired_policy_disagreement",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_draft_edges")[1]
    rows = []
    files = {}
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        pred = checked(head, hf, i)
        if d["design"] != c["design_id"] or old["input"] != df[name]:
            raise ValueError("Different image")
        labels = expected(*reference(truth[c["garment_id"]]))
        result = {
            a: list(
                evaluate(
                    a, text[a][i - 1], old, d["drawings"][a], pred["drafts"][a], labels
                )
            )
            for a in ARMS
        }
        row = {
            "rank": i,
            "source": h,
            "input": hf[name],
            "grade": lf[name],
            "results": result,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(result)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "draw", "lookup", "refs", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
