"""Compare a drawing-only warning to independently transferred lower bounds and source geometry."""

import argparse
from pathlib import Path

from bound_free_seams import floor_gap
from bound_paired_assignments import DRAW, LOOK
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from refine_seam_steps import frozen, interval
from score_rule_recovery import agreement, expected
from score_stitch_program import parse_output, reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from solve_local_seam_graph import residual

from sewable.gen.stitch_program import compact


def warn(p, ops):
    fixed = frozen(p)
    out = {}
    for op in ops:
        if residual(p, op) <= 3:
            continue
        gap = floor_gap(op, *[interval(p, x, fixed) for x in op[1:3]])
        if gap > 3.00001:
            out[pair(*op[1:3])] = gap
    return out


def measure(p, ops, archive, links, ref):
    alerts = warn(p, ops)
    gt, graph = ref
    truth = expected(gt, graph)
    labels = {pair(*op[1:3]): op for op in ops}
    blocked = {
        pair(*op[1:3]): op
        for op, g in zip(archive["operations"], archive["gaps"], strict=True)
        if g.get("lower", 0) > 3.00001
    }
    if (
        len(links) != len(p.stitches)
        or len(labels) != len(links)
        or len(truth) != len(links)
    ):
        raise ValueError("Incomplete map")
    seen = set()
    proof = []
    for s, link in zip(p.stitches, links, strict=True):
        key = pair(s.a, s.b)
        ga, gb = link["gt"]
        target = pair(ga, gb)
        if target in seen or link["source"] != "gt_match":
            raise ValueError("Ambiguous link")
        seen.add(target)
        kind, donor, value, length = truth[target]
        direction = tuple(s.a if tuple(ga) == donor else s.b)
        other = next(x for x in target if tuple(x) != donor)
        request = [kind, donor, other] + ([value] if kind != "seam_equal" else [])
        hit = agreement(kind, value, length, labels[key], direction)
        if key in blocked:
            op = blocked[key]
            if op[0] != kind or (
                kind != "seam_equal" and (tuple(op[1]) != direction or op[3] != value)
            ):
                raise ValueError("Different declared instruction")
        proof.append(
            {
                "blocked": int(key in blocked),
                "alert": int(key in alerts),
                "source_bad": int(residual(gt, request) > 3),
                "correct": hit.get("three", 0),
                "exact": hit.get("exact", 0),
            }
        )
    bad = [x for x in proof if x["blocked"]]
    if len(bad) != len(blocked):
        raise ValueError("Missing certificate")
    return {
        "complete": 1,
        "excluded": int(bool(bad)),
        "source_clean": int(not any(x["source_bad"] for x in proof)),
        "excluded_clean": int(bool(bad) and not any(x["source_bad"] for x in proof)),
        "excluded_clean_edge": int(any(not x["source_bad"] for x in bad)),
        "alerted": int(bool(alerts)),
        "both": int(bool(alerts and bad)),
        "same_seam": int(bool(alerts.keys() & blocked.keys())),
        "blocked": len(bad),
        "blocked_source_bad": sum(x["source_bad"] for x in bad),
        "blocked_correct": sum(x["correct"] for x in bad),
        "blocked_exact": sum(x["exact"] for x in bad),
        "blocked_alert": sum(x["alert"] for x in bad),
        "warning_edges": len(alerts),
    }, proof


def tables(rows):
    out = []
    for k in rows[0]["results"]:
        vals = [r["results"][k] for r in rows if r["results"][k]]
        if vals:
            out.append(
                dict(
                    support="complete",
                    method=k,
                    n=len(vals),
                    **{f: sum(v[f] for v in vals) for f in vals[0]},
                )
            )
    return {"scores.csv": out}


def run(validation, refs, draw, lookup, head, first):
    out = head / "bound_alerts"
    root = head / "seam_bounds"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Wrong inputs")
    m, bf = inputs(root, "all", "bound_free_seams")
    lm, lf = inputs(lookup, "all", "grade_stitch_addresses")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    if (
        m["lookup"] != LOOK
        or lm["refs"] != digest(refs)
        or any(digest(Path("sewable", k + ".py")) != v for k, v in m["modules"].items())
    ):
        raise ValueError("Wrong labels")
    data, text = predictions(validation)
    cases = data["cases"][: 8 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "bounds": digest(root / "all/done.json"),
            "lookup": LOOK,
            "draw": DRAW,
            "indices": m["indices"],
            "helpers": signature(
                (
                    "bound_free_seams",
                    "refine_seam_steps",
                    "select_by_draft",
                    "score_stitch_program",
                    "score_rule_recovery",
                    "grade_stitch_addresses",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "paired_controls",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_bound_signals")[1]
    saved = {}
    rows = []
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        old = checked(lookup, lf, i)
        src = checked(root, bf, i)
        x = checked(draw, df, i)
        if (
            src["input"] != lf[name]
            or old["input"] != df[name]
            or x["design"] != c["design_id"]
        ):
            raise ValueError("Wrong pair")
        row = {
            "source": stamp,
            "rank": i,
            "input": bf[name],
            "results": {},
            "proof": {},
        }
        for a in ARMS:
            evidence = src["proof"][a]
            for k in ("procedure", "emitted") if a == "program" else ("procedure",):
                key = a + "_" + k
                row["results"][key] = None
                if evidence is None:
                    continue
                p, emitted, _ = parse_output(text[a][i - 1], a)
                variants = x["drawings"][a]["variants"]
                v = variants[k]
                if "owner" in v:
                    v = variants[v["owner"]]
                if v["status"] != "ok" or (
                    k == "emitted" and compact(v["operations"]) != compact(emitted)
                ):
                    raise ValueError("Expected original predictor")
                row["results"][key], row["proof"][key] = measure(
                    p,
                    v["operations"],
                    evidence,
                    old["proof"][a]["initial"],
                    reference(truth[c["garment_id"]]),
                )
                hits = sum(x["correct"] for x in row["proof"][key])
                if hits != old["results"][key]["correct"]:
                    raise ValueError("Original agreement count changed")
        if pilot and i <= 8 and checked(out, pilot, i) != row:
            raise ValueError("Changed pilot")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
