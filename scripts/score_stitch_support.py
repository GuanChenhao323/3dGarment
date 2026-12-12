"""Stratify already-graded paired generations without exposing structural targets to inference."""

import argparse
import csv
import json
from pathlib import Path

from audit_stitch_novelty import LEVELS, index, records, support
from predict_stitch_program import digest, read, record_json
from score_stitch_program import METHODS
from stitch_topology import decoded, structure

from sewable.core.pattern import Pattern


def compare(lut, gt, case, arm, trace, table):
    keys = lut.keys(structure(json.loads(gt["geometry_text"])))
    group = support(lut.seen(keys))
    rows = []
    raw = None
    for method in METHODS[arm]:
        key = case["rank"], arm, method
        metrics = table[key]
        evidence = trace["arms"].get(method, {})
        ok = metrics["status"] in ("ok", "no_match")
        if ok != ("pattern" in evidence) or metrics["status"] not in (
            "ok",
            "no_match",
            "generation_rejected",
            "relation_rejected",
            "solver_failed",
        ):
            raise ValueError("Missing pattern or changed status")
        matches = (0, 0, 0)
        if ok:
            p = Pattern.from_json(evidence["pattern"])
            if len(p.stitches) != int(metrics["n_pred"]):
                raise ValueError("Stitch count changed")
            identity = (
                tuple(sorted((s.a, s.b, s.flip) for s in p.stitches)),
                {name: panel.endpoints for name, panel in p.panels.items()},
            )
            if method == "raw":
                raw = identity
            if identity != raw:
                raise ValueError("Repair changed structure")
            try:
                predicted = lut.keys(decoded(p), prediction=True)
            except ValueError:
                # Rejection for this diagnostic only. The original T2 is preserved.
                predicted = (None,) * 3
            matches = tuple(int(a == b) for a, b in zip(keys, predicted, strict=True))
        t2, complete, strict = (int(metrics[k]) for k in ("t2", "complete", "strict"))
        if (
            any(x not in (0, 1) for x in (t2, complete, strict))
            or strict != t2 * complete
            or (not ok and t2)
        ):
            raise ValueError("Inconsistent scores")
        rows.append(
            dict(
                rank=case["rank"],
                arm=arm,
                method=method,
                group=group,
                status=metrics["status"],
                **dict(zip(LEVELS, matches, strict=True)),
                t2=t2,
                complete=complete,
                joint=matches[-1] * strict,
            )
        )
    return rows


def rollup(rows, n):
    expected = {(i, a, m) for i in range(1, n + 1) for a in METHODS for m in METHODS[a]}
    if (
        n < 1
        or len(rows) != len(expected)
        or {(r["rank"], r["arm"], r["method"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete paired denominator")
    labels = {}
    for r in rows:
        if labels.setdefault(r["rank"], r["group"]) != r["group"]:
            raise ValueError("Different target support between arms")
    result = {}
    for level in ("all", "seen", "unseen", "new_panels", "new_runs", "new_exact"):
        subset = [
            r
            for r in rows
            if level == "all"
            or level == r["group"]
            or (level == "unseen" and r["group"] != "seen")
        ]
        result[level] = {}
        for arm in METHODS:
            for m in METHODS[arm]:
                g = [r for r in subset if r["arm"] == arm and r["method"] == m]
                result[level][arm + "_" + m] = {
                    "n": len(g),
                    **{k: sum(x[k] for x in g) for k in (*LEVELS, "t2", "joint")},
                }
    return result


def run(paired, predictions, scores, refs, out):
    manifest = read(predictions / "inputs.json")
    schedule = read(paired / "paired.json")
    protocol = read(scores / "protocol.json")
    summary = read(scores / "summary.json")
    cases = manifest["cases"]
    train = paired / "geometry.train.jsonl"
    if (
        manifest["paired"] != digest(paired / "paired.json")
        or digest(train) != schedule["train"]["geometry"]["sha256"]
        or protocol["reference"] != digest(refs)
        or any(
            protocol[a]["inputs"] != digest(predictions / "inputs.json")
            for a in METHODS
        )
        or manifest["split"] not in ("val", "test")
        or (manifest["split"] == "test" and (schedule["smoke"] or len(cases) != 2000))
    ):
        raise ValueError("Mismatched protocol")
    lut, ids = index(train)
    if len(ids) != schedule["sizes"]["train"]:
        raise ValueError("Wrong training inventory")
    wanted = {x["garment_id"] for x in cases}
    answers = [r for r in records(refs) if r["garment_id"] in wanted]
    truth = {r["garment_id"]: r for r in answers}
    if (
        len(answers) != len(cases)
        or set(truth) != wanted
        or len({x["design_id"] for x in cases}) != len(cases)
    ):
        raise ValueError("Reference mismatch")
    with (scores / "scores.csv").open() as f:
        tab = list(csv.DictReader(f))
    table = {(int(x["rank"]), x["arm"], x["method"]): x for x in tab}
    if len(table) != len(tab) or len(tab) != len(cases) * sum(
        map(len, METHODS.values())
    ):
        raise ValueError("Duplicate or missing score")
    rows = []
    for i, x in enumerate(cases, 1):
        r = truth[x["garment_id"]]
        if (
            x["rank"] != i
            or r["split"] != manifest["split"]
            or r["images"] != x["images"]
            or r["design_id"] != x["design_id"]
            or x["design_id"] in ids
        ):
            raise ValueError("Held-out design mismatch")
        for a in METHODS:
            rows.extend(
                compare(lut, r, x, a, read(scores / f"{a}_{i:04d}.json"), table)
            )
    result = rollup(rows, len(cases))
    for k, v in result["all"].items():
        if any(summary[k][s] != v[s] for s in ("n", "t2")):
            raise ValueError("T2 mismatch")
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "inputs": digest(predictions / "inputs.json"),
            "table": digest(scores / "scores.csv"),
            "source": digest(scores / "protocol.json"),
            "index": digest(Path(__file__).with_name("stitch_topology.py")),
            "script": digest(Path(__file__)),
        },
    )
    with (out / "support.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    record_json(out / "support.json", result)
    print(result["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "predictions", "scores", "refs", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
