"""Compare declared relations, physical length compatibility and predictions on a frozen view."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ablation_grade import SEAM, TYPES, _edge_key
from compare_visible_repairs import length_relation
from prepare_recovered_drapes import record_json

from sewable.check.seamline import seam_line_residual
from sewable.core.constraints import ConstraintGraph
from sewable.core.pattern import Pattern
from sewable.gen.metrics import constraint_pr
from sewable.gen.schema import _safe_name


def parameter(c):
    return c.get("r", c.get("r_max"))


def analyze(raw, record, arm, clean):
    gid = record["id"].split(":")[0]
    if gid != raw["id"]:
        raise ValueError("Source and prediction rosters differ")
    pattern = Pattern.from_json(raw["pattern"])
    taken = set()
    names = {k: _safe_name(k, taken) for k in raw["pattern"]["panels"]}
    archived = {}
    for c in raw["constraints"]["constraints"]:
        if c["type"] in SEAM:
            a, b = (c["args"][k] for k in ("a", "b"))
            key = frozenset(((names[a[0]], a[1]), (names[b[0]], b[1])))
            if key in archived:
                raise ValueError("Duplicate source declaration")
            archived[key] = c
    ref = ConstraintGraph.load(arm / "gt" / (gid + ".constraints.json"))
    pred = ConstraintGraph.load(arm / "pred" / (gid + ".constraints.json"))
    current = Pattern.load(arm / "gt" / (gid + ".pattern.json"))
    initial = Pattern.load(clean / "gt" / (gid + ".pattern.json"))
    matched = {g for _, g in constraint_pr(pred, ref, types=TYPES)["matches"]}
    choices = defaultdict(list)
    for c in pred.constraints:
        if c.type in SEAM:
            choices[_edge_key(c)].append(c)
    counted = Counter()
    rows = []
    for g in ref.constraints:
        if g.type not in SEAM:
            continue
        key = _edge_key(g)
        c = archived.pop(key)
        params = c["args"]
        a, b = [tuple(params[k]) for k in ("a", "b")]
        left, right = [(names[k], i) for k, i in (a, b)]
        if c["type"] != g.type or (
            g.type != "seam_equal"
            and (
                left != tuple(g.args["a"])
                or abs(parameter(params) - parameter(g.args)) > 0.00051
            )
        ):
            raise ValueError("Unrounded source does not match frozen graph")
        la, lb = [pattern.edge(k).length() for k in (a, b)]
        va, vb = [current.edge(k).length() for k in (left, right)]
        ca, cb = [initial.edge(k).length() for k in (left, right)]
        residual = seam_line_residual(g.type, la, lb, parameter(params))
        clean_residual = seam_line_residual(g.type, ca, cb, parameter(g.args))
        input_residual = seam_line_residual(g.type, va, vb, parameter(g.args))
        meta = c["meta"]
        status = (
            "program_mismatch"
            if meta.get("program_mismatch_unexplained")
            else meta.get("uncertain_cause")
            or ("uncertain" if meta.get("intent_uncertain") else "ordinary")
        )
        label = choices.get(key, [])
        baseline = length_relation(left, right, va, vb)
        outputs = {"rule": baseline, "model": None}
        if len(label) == 1:
            p = label[0]
            outputs["model"] = [
                p.type,
                tuple(p.args["a"]),
                tuple(p.args["b"]),
                parameter(p.args),
            ]
        arms = {}
        for method, guess in outputs.items():
            typ = guess[0] if guess else "missing_or_multiple"
            oriented = bool(
                typ == g.type and (typ == "seam_equal" or tuple(guess[1]) == left)
            )
            native_error = None
            if oriented:
                native_error = seam_line_residual(
                    typ, la, lb, guess[3] if typ != "seam_equal" else None
                )
            arms[method] = {
                "type": typ,
                "direction_ok": oriented,
                "native_residual_mm": native_error,
            }
        counted[g.type] += int(g.id in matched)
        rows.append(
            {
                "id": gid,
                "edges": [left, right],
                "type": g.type,
                "annotation": status,
                "rule_seq": meta.get("rule_seq"),
                "native_residual_mm": residual,
                "clean_encoded_residual_mm": clean_residual,
                "view_residual_mm": input_residual,
                "full_match": g.id in matched,
                "arms": arms,
            }
        )
    if archived or any(counted[k] != record["per_type"].get(k, [0])[0] for k in SEAM):
        raise ValueError("Missing source relation or different graded match count")
    return rows


def describe(rows):
    return {
        "seams": len(rows),
        "garments": len({r["id"] for r in rows}),
        "full_match": sum(r["full_match"] for r in rows),
        "native_compatible": sum(r["native_residual_mm"] <= 3 for r in rows),
        "arms": {
            m: {
                "types": dict(Counter(r["arms"][m]["type"] for r in rows)),
                "direction_ok": sum(r["arms"][m]["direction_ok"] for r in rows),
                "same_type_direction_native_within_3mm": sum(
                    r["arms"][m]["native_residual_mm"] is not None
                    and r["arms"][m]["native_residual_mm"] <= 3
                    for r in rows
                ),
            }
            for m in ("model", "rule")
        },
    }


def run(a):
    if not all((p / "complete").is_file() for p in (a.arm, a.clean)):
        raise ValueError("Incomplete frozen arm")
    grade = json.loads((a.arm / "grade.json").read_text())["views"]["b"]
    per = {r["id"].split(":")[0]: r for r in grade["per_record"]}
    if len(per) != grade["n"] or grade["n"] != 500:
        raise ValueError("Invalid frozen roster")
    rows = []
    with a.rules.open() as f:
        for row in map(json.loads, f):
            rows.extend(analyze(row, per.pop(row["id"]), a.arm, a.clean))
    if per:
        raise ValueError("Incomplete archived harvest")
    groups = {}
    for typ in SEAM:
        rs = [r for r in rows if r["type"] == typ]
        parts = {
            "all": rs,
            "compatible": [r for r in rs if r["native_residual_mm"] <= 3],
            "incompatible": [r for r in rs if r["native_residual_mm"] > 3],
            "new_failure": [
                r
                for r in rs
                if max(r["native_residual_mm"], r["clean_encoded_residual_mm"]) <= 3
                and r["view_residual_mm"] > 3
            ],
        }
        for flag in sorted({r["annotation"] for r in rs}):
            parts["annotation/" + flag] = [r for r in rs if r["annotation"] == flag]
        groups[typ] = {k: describe(v) for k, v in parts.items()}
    record_json(
        a.out,
        json.loads(json.dumps({"arm": a.arm.name, "groups": groups, "seams": rows})),
    )
    print(a.arm.name, len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("arm", "clean", "rules", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    run(ap.parse_args())
