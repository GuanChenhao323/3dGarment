"""Bound directed reference residuals on fully matched 8B development drawings only."""

import argparse
import json
from pathlib import Path

from bound_paired_assignments import LOOK
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_controls import references
from predict_stitch_program import digest, record_json
from refine_seam_steps import frozen, interval, refine
from score_coupled_images import displacement
from score_stitch_program import matched_ops, parse_output, reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from solve_local_seam_graph import residual, solve_local

from sewable.eval.sewability import intent_transfer
from sewable.gen.stitch_program import compact


def floor_gap(op, left, right):
    """A relaxation. We need both inequalities, with a different reverse factor for ease."""
    lo, hi = left
    rl, rh = right
    if op[0] == "gather":
        return max(0.0, lo / op[3] - rh, rl - hi / op[3])
    if op[0] == "ease":
        return max(0.0, lo / (1 + op[3]) - rh, rl - hi)
    if op[0] == "seam_equal":
        return max(0.0, lo - rh, rl - hi)
    raise ValueError("Unsupported instruction")


def evaluate(text, arm, old, truth):
    scores = old["results"][arm + "_equal"]
    outcome = {
        "rejected": scores["generation_rejected"],
        "complete": scores["complete"],
    }
    if not scores["complete"]:
        return outcome, None
    p = parse_output(text, arm)[0]
    grade, info = intent_transfer(p, *truth)
    ops = matched_ops(grade)
    if (
        info["per_stitch"] != old["proof"][arm]["initial"]
        or info["n_declared"]
        or not 0 < len(ops) == len(p.stitches) == len(truth[0].stitches)
    ):
        raise ValueError("Changed complete transfer")
    fixed = frozen(p)
    q = solve_local(p, ops)
    t, trace = refine(p, ops)
    trials = (p, q, t)
    if max(displacement(p, x) for x in trials) > 10.00001:
        raise ValueError("Motion overflow")
    gaps = []
    for op in ops:
        errors = [residual(x, op) for x in trials]
        # A witnessed pass already precludes a positive exclusion certificate.
        if min(errors) <= 3:
            gaps.append({"errors": errors})
            continue
        a, b = [interval(p, r, fixed) for r in op[1:3]]
        bound = floor_gap(op, a, b)
        if bound > min(errors) + 1e-5:
            raise ValueError("Lower bound exceeds witness")
        gaps.append({"errors": errors, "lower": bound, "ranges": [a, b]})
    failures = [sum(int(g["errors"][i] > 3) for g in gaps) for i in range(3)]
    excluded = [ops[i][0] for i, g in enumerate(gaps) if g.get("lower", 0) > 3.00001]
    v, w = failures[1:]
    if excluded and (not v or not w):
        raise ValueError("Inconsistent certificate")
    outcome.update(
        raw_miss=int(bool(failures[0])),
        single_miss=int(bool(v)),
        repeat_miss=int(bool(w)),
        recovered=int(bool(v) and not w),
        lost=int(bool(w) and not v),
        excluded=int(bool(excluded)),
        unresolved=int(bool(v and w) and not excluded),
        single_bad=v,
        repeat_bad=w,
        blocked_edges=len(excluded),
        plain=excluded.count("seam_equal"),
        ease=excluded.count("ease"),
        gather=excluded.count("gather"),
    )
    return outcome, {"operations": ops, "gaps": gaps, "steps": trace}


def tables(rows):
    out = []
    for arm in ARMS:
        g = [x["counts"][arm] for x in rows]
        names = (
            "rejected",
            "complete",
            "raw_miss",
            "single_miss",
            "repeat_miss",
            "recovered",
            "lost",
            "excluded",
            "unresolved",
            "single_bad",
            "repeat_bad",
            "blocked_edges",
            "plain",
            "ease",
            "gather",
        )
        counts = {k: sum(x.get(k, 0) for x in g) for k in names}
        if counts["single_miss"] != sum(
            counts[k] for k in ("recovered", "excluded", "unresolved")
        ):
            raise ValueError("Partition mismatch")
        out.append(dict(support="all", method=arm, n=len(g), **counts))
    return {"scores.csv": out}


def run(validation, refs, lookup, head, first):
    out = head / "seam_bounds"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Wrong study")
    meta, files = inputs(lookup, "all", "grade_stitch_addresses")
    if meta["refs"] != digest(refs) or meta["transfer"] != digest(
        Path("sewable/eval/sewability.py")
    ):
        raise ValueError("Reference drift")
    data, text = predictions(validation)
    cases = data["cases"][: 8 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "lookup": LOOK,
            "indices": list(range(1, 501)),
            "helpers": signature(
                (
                    "refine_seam_steps",
                    "select_by_draft",
                    "score_stitch_program",
                    "grade_stitch_addresses",
                    "solve_local_seam_graph",
                    "repair_rectangular_panels",
                    "paired_controls",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in (
                    "core/geometry",
                    "core/pattern",
                    "check/seamline",
                    "eval/sewability",
                    "solver/solve",
                )
            },
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "bound_free_seams")[1]
    saved = {}
    rows = []
    for i, c in enumerate(cases, 1):
        name = f"case_{i:03d}.json"
        old = checked(lookup, files, i)
        row = {
            "source": stamp,
            "rank": i,
            "input": files[name],
            "counts": {},
            "proof": {},
        }
        for a in ARMS:
            row["counts"][a], row["proof"][a] = evaluate(
                text[a][i - 1], a, old, reference(truth[c["garment_id"]])
            )
        if pilot and i <= 8 and compact(checked(out, pilot, i)) != compact(row):
            raise ValueError("Pilot drift")
        record_json(out / name, json.loads(compact(row)))
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
