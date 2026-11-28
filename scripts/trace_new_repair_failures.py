"""Trace newly induced failures through the observed repair candidates and graph declarations."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate_paired_repair_evidence import EPS, effects
from score_paired_replication import NEW_FAILURE, PRIMARY, contrast, summarize
from trace_sparse_repairs import by_id


def analyze(pairs, routes, traces):
    counts = defaultdict(Counter)
    cases = []
    if len(pairs) != 488 or [a["id"] for a in pairs] != [b["id"] for b in routes]:
        raise ValueError("Expected aligned post-pilot clean/sparse candidate archives")
    for twin, route in zip(pairs, routes, strict=True):
        clean, sparse = (twin[v] for v in ("clean", "sparse"))
        if not clean["raw_pass"] or sparse["raw_pass"]:
            continue
        if clean["policies"]["shape_or_calibrated_seam"]["mae_mm"] > EPS:
            raise ValueError(
                "This diagnosis conditions on clean originals preserved by the model"
            )
        raw = sparse["raw_error"]
        menu = {
            k: v
            for k, v in route["candidates"].items()
            if k != "solver" or route["solver_feasible"]
        }
        selected = sparse["policies"]["shape_or_calibrated_seam"]
        if menu[selected["choice"]]["mae_mm"] != selected["mae_mm"]:
            raise ValueError("Archived deployed and candidate geometry differ")
        wins = [
            k for k, v in menu.items() if v["checks_pass"] and v["mae_mm"] < raw - EPS
        ]
        if selected["choice"] in wins:
            group = "deployed_success"
        elif wins:
            group = "selection_miss"
        elif any(v["checks_pass"] for v in menu.values()):
            group = "passing_without_geometric_gain"
        else:
            group = "no_program_passing_candidate"
        gid = twin["id"]
        seams = traces[gid]["seams"]
        failing = [s for s in seams if s["before_status"] == "fail"]
        trace = {
            "all_visible_types_correct": all(
                s["truth"] == s["model"]["label"] for s in seams
            ),
            "any_failing_seam_mistyped": any(
                s["truth"] != s["model"]["label"] for s in failing
            ),
            "no_initial_seam_failure": not failing,
            "solver_feasible": bool(route["solver_feasible"]),
        }
        counts[group].update({"designs": 1, **trace})
        cases.append(
            {
                "id": gid,
                "group": group,
                "deployed": selected["choice"],
                "successful_candidates": wins,
                **trace,
            }
        )
    return {"new_failures": len(cases), "counts": counts, "cases": cases}


def shorter_results(path, pairs):
    updated = by_id(path)
    if list(updated) != [r["id"] for r in pairs]:
        raise ValueError("Short-step experiment and reference roster differ")
    cases = list(updated.values())
    for row, orig in zip(cases, pairs, strict=True):
        for v in ("clean", "sparse"):
            measured = row[v]["policies"]["full"]
            expected = orig[v]["policies"]["shape_or_calibrated_seam"]
            if (
                abs(measured["mae_mm"] - expected["mae_mm"]) > EPS
                or measured["checks_pass"] != expected["checks_pass"]
                or row[v]["choice"] != expected["choice"]
            ):
                raise ValueError(f"Full-step candidate changed for {row['id']}")
            row[v]["policies"]["model"] = row[v]["policies"]["first_pass"]
    new = [r for r in cases if r["clean"]["raw_pass"] and not r["sparse"]["raw_pass"]]
    counts = {}
    for p in ("full", "first_pass", "half"):
        counts[p] = dict(sum_counters(effects(r, p) for r in cases))
    return {
        "counts": counts,
        "shortened_sparse": sum(r["sparse"]["alpha"] < 1 for r in cases),
        "comparisons": {
            p: {
                "primary": contrast(cases, p, PRIMARY),
                "new_failures": contrast(new, p, NEW_FAILURE),
            }
            for p in ("full", "half")
        },
    }


def compare_rules(model, length, equal):
    cases = []
    for m, l, e in zip(model, length, equal, strict=True):
        if not m["id"] == l["id"] == e["id"]:
            raise ValueError("Unmatched graph controls")
        row = {"id": m["id"]}
        for v in ("clean", "sparse"):
            baseline = {k: m[v][k] for k in ("raw_pass", "raw_error")}
            if any(r[v][k] != val for r in (l, e) for k, val in baseline.items()):
                raise ValueError("Graph controls use different raw geometries")
            policies = {
                k: r[v]["policies"]["shape_or_calibrated_seam"]
                for k, r in (("model", m), ("length", l), ("equal", e))
            }
            policies["ungated"] = m[v]["policies"]["route"]
            row[v] = {**baseline, "policies": policies}
        cases.append(row)
    return summarize(cases)


def sum_counters(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "route", "trace", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--shorter", type=Path)
    p.add_argument("--controls", nargs=2, type=Path, metavar=("LENGTH", "EQUAL"))
    a = p.parse_args()
    pairs = json.loads(a.paired.read_text())["cases"]
    result = analyze(pairs, json.loads(a.route.read_text())["cases"], by_id(a.trace))
    if a.shorter:
        result["shorter"] = shorter_results(a.shorter, pairs)
    if a.controls:
        result["graph_controls"] = compare_rules(
            pairs, *(json.loads(f.read_text())["cases"] for f in a.controls)
        )
    with a.out.open("x") as stream:
        json.dump(result, stream, indent=2)


if __name__ == "__main__":
    main()
