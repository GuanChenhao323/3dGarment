"""Paired shortening decisions on locked, previously verified image generations."""

import argparse
import json
from pathlib import Path

import numpy as np
from add_ease_instructions import attach
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from free_boundary_lengths import restore
from grade_stitch_vertex import as_trace
from predict_stitch_program import digest, record_json
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import SCRIPT_NAMES, materialize
from score_stitch_program import checked as check_pattern
from score_stitch_program import parse_output
from seam_fragments import signature
from shorten_one_edge import shorten
from solve_local_seam_graph import residual
from summarize_visual_mates import interval

from sewable.eval.sewability import t2_from_report
from sewable.gen.stitch_program import compact, expand

SOURCES = (
    *SCRIPT_NAMES,
    "add_ease_instructions",
    "compare_ease_labels",
    "sweep_ease_minimum",
)
ARMS = ("original", "measured", "measured4", "program", "fixed5", "always", "reference")
REASONS = ("same_panel", "linkage", "cut", "ok")


def prepare(entry, added, learned, sweep):
    obj = entry["drawing"]["geometry"]
    old = entry["rules"]
    program = added["entries"]["separate"]["rules"]
    if (
        learned["input"] != sweep["input"]
        or learned["codes"]["geometry"] != sweep["codes"]["0"]
        or attach(old, learned["codes"]["program"]) != program
    ):
        raise ValueError("Changed supervision control")
    alternatives = {
        "original": old,
        "measured": attach(old, sweep["codes"]["0"]),
        "measured4": attach(old, sweep["codes"]["4"]),
        "program": program,
        "fixed5": [
            ["ease", c[1], 0.05] if c and c[0] == "ease" else c for c in program
        ],
    }
    rules = {k: expand(obj, c) for k, c in alternatives.items()}
    p = parse_output(compact(obj), "geometry")[0]
    return p, restore(p, **entry["solution"]["step"]), rules


def propose(p, rules):
    for i, op in enumerate(rules["original"]):
        a, b = map(tuple, op[1:3])
        for side, (x, y) in enumerate(((a, b), (b, a))):
            q, step = shorten(p, x, y)
            row = {"stitch": i, "side": side, **step}
            if q is not None:
                dist = {k: float(residual(q, ops[i])) for k, ops in rules.items()}
                row.update(
                    residuals=dist,
                    accept={**{k: int(v <= 3) for k, v in dist.items()}, "always": 1},
                )
            yield row, q


def classify(ref, op):
    if op[0] != "ease":
        return op[0]
    return "donor" if tuple(ref) == tuple(op[1]) else "receiver"


def passes(p, g):
    report, _, seen = check_pattern(p, g)
    if (
        seen != {pair(s.a, s.b) for s in p.stitches}
        or report["summary"]["T1"]["status"] == "fail"
    ):
        raise ValueError("Unexpected cut or missing edge")
    return int(t2_from_report(report))


def grade(ref, records):
    entries, traces = materialize(*records[:7])
    raw, p, rules = prepare(entries["separate"], *records[7:])
    tr = as_trace(traces["separate"])
    _, _, g = mapping_of(raw, ref, tr)
    truth = {pair(*x[1:3]): x for x in tr["oracle"]}
    if (
        len(truth) != len(p.stitches)
        or not passes(p, g)
        or any(residual(p, x) > 3 for x in truth.values())
    ):
        raise ValueError("Unverified starting point")
    rows = []
    for row, q in propose(p, rules):
        i = row["stitch"]
        op = truth[pair(*rules["original"][i][1:3])]
        row["group"] = classify(row["ref"], op)
        if q is not None:
            gap = float(residual(q, op))
            row["accept"]["reference"] = int(gap <= 3)
            row["t2"] = passes(q, g)
            row["feasible"] = int(gap <= 3 and row["t2"])
            row["gap"] = gap
        rows.append(row)
    return rows


def counts(rows, arm):
    out = {k: sum(r["status"] == k for r in rows) for k in REASONS}
    valid = [r for r in rows if r["status"] == "ok"]
    accepted = [r for r in valid if r["accept"][arm]]
    good = sum(r["feasible"] for r in accepted)
    feasible = sum(r["feasible"] for r in valid)
    if sum(out.values()) != len(rows):
        raise ValueError("Unknown outcome")
    return {
        "requests": len(rows),
        **out,
        "feasible": feasible,
        "retained": good,
        "missed": feasible - good,
        "unsafe": len(accepted) - good,
        "unsafe_t2_only": sum(
            r["accept"]["reference"] and not r["t2"] for r in accepted
        ),
        "any_retained": int(good > 0),
        "any_unsafe": int(len(accepted) > good),
    }


def report(rows):
    table, contrasts = [], []
    for tag in ("all", "seam_equal", "donor", "receiver", "gather"):
        data = [[r for r in row if tag == "all" or r["group"] == tag] for row in rows]
        values = {m: [counts(r, m) for r in data] for m in ARMS}
        for m, seq in values.items():
            table.append(
                {
                    "support": tag,
                    "arm": m,
                    "designs": len(seq),
                    "exposed": sum(bool(x) for x in data),
                    **{k: sum(d[k] for d in seq) for k in seq[0]},
                }
            )
        for base in ARMS:
            if base == "program":
                continue
            keys = ["retained", "unsafe"]
            paired = np.array(
                [
                    [a[k] - b[k] for k in keys]
                    for a, b in zip(values["program"], values[base], strict=True)
                ]
            )
            for k, delta, band in zip(keys, paired.T, interval(paired), strict=True):
                contrasts.append(
                    {
                        "support": tag,
                        "arm": "program",
                        "base": base,
                        "metric": k,
                        "increased": int((delta > 0).sum()),
                        "decreased": int((delta < 0).sum()),
                        "delta": int(delta.sum()),
                        "mean_micro": int(band[0]),
                        "low_micro": int(band[1]),
                        "high_micro": int(band[2]),
                    }
                )
    return {"edits.csv": table, "effects.csv": contrasts}


def run(paired, refs, roots, out, first):
    meta, locks = zip(
        *(inputs(d, "all", s) for d, s in zip(roots, SOURCES, strict=True)), strict=True
    )
    if not out.resolve().is_relative_to(Path.home().resolve()) or meta[7][
        "paired"
    ] != digest(paired / "paired.json"):
        raise ValueError("Invalid output or cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta[4]["helpers"],
                **signature(
                    (
                        *SOURCES,
                        "shorten_one_edge",
                        "score_rule_recovery",
                        "run_free_boundary",
                        "compare_vertex_transfer",
                    )
                ),
            },
            "inputs": [digest(d / "all/done.json") for d in roots],
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "audit_alterations")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs), 1):
        ev = checked(roots[5], locks[5], i)
        if not ev["scores"]["separate"]["verified"]:
            continue
        f = f"case_{i:03d}.json"
        hh = [h[f] for h in locks]
        dest = out / f
        if not first and len(rows) < 8:
            item = checked(out, pilot, i)
            if item["input"] != hh:
                raise ValueError("Pilot changed")
        else:
            seq = [checked(d, h, i) for d, h in zip(roots, locks, strict=True)]
            if seq[7]["input"][1:4] != [hh[j] for j in (1, 6, 3)] or seq[8][
                "input"
            ] != [seq[7]["input"][j] for j in (0, 4)]:
                raise ValueError("Prediction mismatch")
            item = {
                "source": stamp,
                "input": hh,
                "rank": i,
                "requests": grade(ref, seq),
            }
            record_json(dest, json.loads(compact(item)))
        rows.append(item["requests"])
        files[f] = digest(dest)
        print("designs", len(rows), "requests", sum(map(len, rows)), flush=True)
        if first and len(rows) == 8:
            break
    if len(rows) != (8 if first else 111) or (
        not first and sum(map(len, rows)) != 3852
    ):
        raise ValueError("Cohort changed")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paired", type=Path)
    ap.add_argument("refs", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(SOURCES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
