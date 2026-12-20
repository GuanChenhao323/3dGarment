"""Test if errors at the same roster are synchronized seam subdivisions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from audit_realized_graphs import named
from audit_sewn_order import sewn
from check_plan_evidence import render
from direct_gather_mode import finish
from draw_port_stream import checked
from paired_runs import reduce_runs
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from experiments.structure import audit_atomic_pairs as audit


def counts(graph):
    return Counter(tuple(sorted([p, q])) for (p, _), (q, _), _ in graph[1])


def inspect(guess, truth, commands):
    target = counts(truth)
    pred = counts(guess)
    changes = set()
    for k in pred.keys() | target.keys():
        if pred[k] != target[k]:
            changes.add(
                "loop"
                if k[0] == k[1]
                else "neighbor"
                if min(pred[k], target[k]) == 0
                else "parallel"
            )
    if not changes:
        raise ValueError("Expected a count mismatch")
    a, _ = reduce_runs(guess)
    b, groups = reduce_runs(truth)
    order = sewn(a, True) == sewn(b, True)
    exact = contour_key(*a) == contour_key(*b)
    mixed = any(
        len(
            {
                (
                    commands[k][0],
                    commands[k][1][0] if commands[k][0] != "seam_equal" else None,
                    commands[k][2],
                )
                for k in group
            }
        )
        > 1
        for group in groups
    )
    return {
        "parallel_only": int(changes == {"parallel"}),
        "neighbor": int("neighbor" in changes),
        "loop": int("loop" in changes),
        "short": int(len(guess[1]) < len(truth[1])),
        "order": int(order),
        "contour": int(exact),
        "mixed": int(mixed),
        "mixed_order": int(mixed and order),
    }


def tables(rows):
    out = []
    for g in ("all", "parallel", "other"):
        group = [
            r["measure"]
            for r in rows
            if r["lost"]
            and (g == "all" or r["measure"]["parallel_only"] == int(g == "parallel"))
        ]
        out.append(
            {
                "group": g,
                "n": len(group),
                **{k: sum(d[k] for d in group) for k in group[0]},
            }
        )
    if out[0]["n"] != 89 or out[1]["n"] != 58:
        raise ValueError("Loss selection changed")
    return {"atom_runs.csv": out}


def run(root, paired, refs, first, published):
    private(root)
    original = root / audit.study.STUDY
    source = root / audit.STUDY
    audit.study.base.check(source, "all")
    if (
        digest(source / "all/done.json")
        != "f224598ded0bca4fb5a4431d9bd6e86f7a2e652deb95cfb34eef35ed73ebfe6d"
        or digest(original / "grade/all/done.json") != audit.GRADE
        or first
        and published
    ):
        raise ValueError("Unrecognized cohort")
    files = read(source / "all/done.json")["files"]
    plans = read(original / "execute/all/done.json")["files"]
    if (
        digest(original / "execute/all/done.json")
        != read(original / "grade/protocol.json")["pred"]
    ):
        raise ValueError("Prediction mismatch")
    targets = cohort(paired, refs)
    stamp = {
        "code": digest(Path(__file__)),
        "previous": digest(source / "all/done.json"),
        "references": digest(refs),
        "paired": digest(paired / "paired.json"),
        "helpers": signature(
            (
                "audit_sewn_order",
                "paired_runs",
                "audit_realized_graphs",
                "score_rule_recovery",
                "score_stitch_program",
                "stitch_topology",
            )
        ),
    }
    out = root / "atom_runs"
    out.mkdir(exist_ok=True)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        audit.study.base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Stale pilot")
    if published:
        audit.study.base.check(out, "all")
    saved = {}
    results = []
    for i in PILOT if first else range(1, 501):
        q = checked(source, files, i)["methods"]
        a, b = q["bundles"], q["free"]
        lost = int(a["same"] and a["hit"] and not b["hit"] and b["count_wrong"])
        data = {}
        if lost:
            guess = named(checked(original / "execute", plans, i)["plans"]["free"])
            ref = targets[i - 1]
            truth = structure(json.loads(ref["geometry_text"]))
            if set(guess[0]) != set(truth[0]) or len(guess[1]) == len(truth[1]):
                raise ValueError("Selection error")
            data = inspect(guess, truth, expected(*reference(ref)))
        row = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "lost": lost,
            "measure": data,
        }
        f = out / f"case_{i:03d}.json"
        if published or not first and i in PILOT:
            if read(f) != row:
                raise ValueError("Different result")
        else:
            record_json(f, row)
        saved[f.name] = digest(f)
        results.append(row)
    reports = {} if first else tables(results)
    if not published:
        finish(out, "first" if first else "all", saved, reports)
    for k, v in reports.items():
        if (
            render(v) != (out / "all" / k).read_bytes()
            or published
            and render(v) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Table changed")
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
