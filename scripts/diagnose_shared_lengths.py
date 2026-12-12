"""Partition independent seam failures on shared-length outputs, without re-solving."""

import argparse
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import materialize
from solve_local_seam_graph import residual
from solve_shared_lengths import PRED, control, groups, plans
from summarize_visual_mates import write

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

REASONS = ("unresolved", "wrong_kind", "wrong_side", "margin", "amount")
COUNTS = (
    "valid",
    "matched",
    "over",
    "harmed",
    "complete",
    "directed",
    "margin_only",
    "reference_pass",
    "unresolved_same_rule",
    "unresolved_reference_pass",
    "unresolved_wrong_kind",
    "unresolved_wrong_side",
    "unresolved_amount",
    "unresolved_equal",
    "unresolved_non_equal",
    "unresolved_fallback",
    "unresolved_reduced",
    "unresolved_full",
    "unresolved_no_op",
    "predicted_fail",
    *REASONS,
)


def mismatch(ref, pred):
    if pair(*ref[1:3]) != pair(*pred[1:3]):
        raise ValueError("Changed pair")
    if ref[0] != pred[0]:
        return "wrong_kind"
    if ref[0] == "seam_equal":
        return "same_rule"
    if tuple(ref[1]) != tuple(pred[1]):
        return "wrong_side"
    return "amount" if ref[3] != pred[3] else "same_rule"


def explain(ref, pred, u, v):
    """Lengths u and v are in the reference order."""
    why = mismatch(ref, pred)
    if seam_line_residual(ref[0], u, v, *ref[3:]) <= 3:
        raise ValueError("Expected failure")
    x, y = (u, v) if tuple(ref[1]) == tuple(pred[1]) else (v, u)
    if seam_line_residual(pred[0], x, y, *pred[3:]) > 3:
        return "unresolved"
    if why in ("wrong_kind", "wrong_side"):
        return why
    if why != "amount":
        raise ValueError("Contradictory residuals")
    # Algebraic diagnostic only. The new length may be geometrically impossible.
    desired = pred[3] * v if pred[0] == "gather" else min(max(u, v), v * (1 + pred[3]))
    return "margin" if seam_line_residual(ref[0], desired, v, ref[3]) <= 3 else "amount"


def assess(p, proposed, trace, record, method):
    result = record[method]
    c = Counter()
    events = []
    if not result["valid"]:
        return dict(c), events
    path = record["paths"][method]
    ref_path = record["paths"]["declared"]
    if ref_path["status"] != "ok":
        raise ValueError("Missing diagnostic projection")
    q = materialize(p, **path["step"])
    by = {pair(*op[1:3]): op for op in proposed}
    before = set(trace["before"])
    ref_bad = set(ref_path["bad"])
    for j, op in enumerate(trace["oracle"]):
        pred = by[pair(*op[1:3])]
        c["predicted_fail"] += int(residual(q, pred) > 3)
        u, v = (q.edge(tuple(k)).length() for k in op[1:3])
        if seam_line_residual(op[0], u, v, *op[3:]) <= 3:
            continue
        label = explain(op, pred, u, v)
        c[label] += 1
        c["harmed"] += int(j not in before)
        c["reference_pass"] += int(j not in ref_bad)
        if label == "unresolved":
            c["unresolved_" + mismatch(op, pred)] += 1
            c["unresolved_reference_pass"] += int(j not in ref_bad)
            c[
                "unresolved_equal" if op[0] == "seam_equal" else "unresolved_non_equal"
            ] += 1
            step = path["step"]
            scale = step["factor"]
            state = (
                "no_op"
                if not step["solution"]
                else "full" if scale == 1 else "reduced" if scale else "fallback"
            )
            c["unresolved_" + state] += 1
        events.append([j, label])
    if (
        [e[0] for e in events] != path["bad"]
        or len(events) != result["over"]
        or c["harmed"] != result["harmed"]
    ):
        raise ValueError("Changed failures")
    c.update(
        {k: result[k] for k in ("valid", "matched", "over", "directed", "complete")}
    )
    c["margin_only"] = int(c["complete"] and c["over"] > 0 and c["margin"] == c["over"])
    return dict(c), events


def summarize(rows):
    table = []
    for tag, g in groups(rows):
        for method in PRED:
            for subset in ("all", "complete"):
                values = [
                    r[method] for r in g if subset == "all" or r[method].get("complete")
                ]
                c = Counter()
                for v in values:
                    c.update(v)
                if c["over"] != sum(c[k] for k in REASONS) or c["unresolved"] != sum(
                    c["unresolved_" + k]
                    for k in ("same_rule", "wrong_kind", "wrong_side", "amount")
                ):
                    raise ValueError("Partition mismatch")
                table.append(
                    dict(
                        support=tag,
                        subset=subset,
                        n=len(values),
                        method=method,
                        **{k: c[k] for k in COUNTS},
                    )
                )
    return table


def run(pred, grade, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    subset = "first" if first else "all"
    tables, n = read_inputs("serial", pred, grade, first)
    meta = read(solved / "protocol.json")
    seal = read(solved / subset / "done.json")
    if (
        meta["source"] != digest(pred / "protocol.json")
        or meta["grade"] != digest(grade / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("solve_shared_lengths.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or seal["source"] != digest(solved / "protocol.json")
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "residual": digest(Path("sewable/check/seamline.py")),
        },
    )
    rows = []
    for i, (d, r) in enumerate(tables["program"][:n], 1):
        name = f"case_{i:03d}.json"
        rec = read(solved / name)
        if (
            rec["source"] != digest(grade / name)
            or rec["rank"] != i
            or seal["files"][name] != digest(solved / name)
        ):
            raise ValueError("Broken source")
        path = out / name
        if not path.exists():
            row = {
                "rank": i,
                "unseen": rec["unseen"],
                "source": seal["files"][name],
                "events": {},
            }
            if d["status"] == "ok":
                trace = control(read(grade / name))
                obj = d["geometry"]
                p = parse_output(compact(obj), "geometry")[0]
                for m, plan in plans(p, obj, r).items():
                    row[m], row["events"][m] = assess(p, plan, trace, rec, m)
            else:
                for m in PRED:
                    row[m] = {}
            record_json(path, row)
        row = read(path)
        if row["rank"] != i or row["source"] != seal["files"][name]:
            raise ValueError("Broken resume")
        row.pop("events")
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    table = summarize(rows)
    write(out / (subset + ".csv"), table)
    print("complete", n, len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "solved", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
