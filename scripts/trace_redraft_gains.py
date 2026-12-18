"""Describe support and overlap of gains from the sealed rule-source comparison."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_paired_redraft import get
from paired_controls import references
from paired_program_peers import archive
from predict_stitch_program import digest
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from trace_paired_policy_disagreement import LOOK, study

LOCK = "ff3600a5f0d14eedf57f8efa946b8e45feb3fd71f36f3460de404ac22eee18b9"
PAIRS = {
    "selected": ("procedure", "measured"),
    "same_m": ("procedure_on_measured", "measured"),
    "same_p": ("procedure", "measured_on_procedure"),
}
METRICS = ("verified", "joint")


def classify(truth):
    values = [v for k, _, v, _ in truth.values() if k == "gather"]
    if not values:
        return "none"
    return "nonmodal" if any(abs(v - 1.1) > 1e-6 for v in values) else "modal_only"


def tables(rows):
    out = []
    details = []
    for m in METRICS:
        for support in ("all", "none", "modal_only", "nonmodal"):
            sel = [r for r in rows if support == "all" or r["gather"] == support]
            if support == "nonmodal" and len(sel) != 303:
                raise ValueError("Different gather support")
            gains = {}
            for key in PAIRS:
                left = [r[m][key][0] for r in sel]
                right = [r[m][key][1] for r in sel]
                wins = [r for r in sel if r[m][key] == [1, 0]]
                gains[key] = {r["rank"] for r in wins}
                counts = Counter(r["group"] for r in wins)
                out.append(
                    {
                        "metric": m,
                        "support": support,
                        "choice": key,
                        "n": len(sel),
                        "procedure": sum(left),
                        "measured": sum(right),
                        "wins": len(wins),
                        "losses": sum(r[m][key] == [0, 1] for r in sel),
                        "groups": len(counts),
                        "largest": max(counts.values(), default=0),
                        "changed_drawing": sum(r["changed"] for r in wins),
                        "new_full_rules": sum(r["full"][key] == [1, 0] for r in wins),
                        "old_t2_failed": sum(not r["old_t2"][key] for r in wins),
                    }
                )
            common = gains["same_m"] & gains["same_p"]
            details.append(
                {
                    "metric": m,
                    "support": support,
                    "all_three": len(common & gains["selected"]),
                    "both_fixed": len(common),
                    "measured_only": len(gains["same_m"] - common),
                    "procedure_only": len(gains["same_p"] - common),
                    "selection_only": len(
                        gains["selected"] - gains["same_m"] - gains["same_p"]
                    ),
                }
            )
    return {"rule_source_groups.csv": out, "rule_source_overlap.csv": details}


def run(val, refs, draw, lookup, root, first, published):
    cases, _, _, lf = study(val, refs, draw, lookup)
    source = root / "redraft_rules_grade"
    if digest(source / "all/done.json") != LOCK:
        raise ValueError("Grade drift")
    _, df = inputs(source, "all", "grade_redraft_controls")
    targets = references(cases[:8] if first else cases, "val", refs)
    out = root / "redraft_origin"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "source_grade": LOCK,
        "lookup": LOOK,
        "refs": digest(refs),
        "helpers": signature(
            (
                "grade_redraft_controls",
                "grade_paired_redraft",
                "score_rule_recovery",
                "score_stitch_program",
                "trace_paired_policy_disagreement",
                "paired_controls",
                "paired_program_peers",
                "compare_vertex_transfer",
                "draw_port_stream",
                "check_plan_evidence",
            )
        ),
    }

    def evaluate(i, name):
        r = checked(source, df, i)
        if r["input"][1] != lf[name]:
            raise ValueError("Order changed")
        truth = expected(*reference(targets[cases[i - 1]["garment_id"]]))

        def outcomes(m):
            return {k: [get(r, a)[m], get(r, b)[m]] for k, (a, b) in PAIRS.items()}

        return {
            "input": df[name],
            "group": r["group"],
            "gather": classify(truth),
            "changed": int(
                r["choices"]["procedure"].split("_")[0]
                != r["choices"]["measured"].split("_")[0]
            ),
            **{m: outcomes(m) for m in METRICS},
            "full": outcomes("full_rule"),
            "old_t2": {k: v[1] for k, v in outcomes("t2").items()},
        }

    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        rows = [checked(out, f, i) for i in range(1, 501)]
        if old != stamp or any(
            r
            != {
                "rank": i,
                "source": digest(out / "protocol.json"),
                **evaluate(i, f"case_{i:03d}.json"),
            }
            for i, r in enumerate(rows, 1)
        ):
            raise ValueError("Different cases")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Different group aggregates")
        print("Verified paired overlap and gather groups")
        return
    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
