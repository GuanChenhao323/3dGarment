"""Trace the local opportunities hidden by whole-garment counts. Diagnostic only."""

import argparse
from collections import Counter
from pathlib import Path

from audit_construction_anchor import NEUTRAL
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

FILES = {
    "bundle_consensus": "construct_bundle_consensus",
    "bundle_consensus_grade": "grade_bundle_consensus",
    "neutral_grade": "grade_neutral_joint",
}


def recover(t, truth, rule):
    # Equality and ease are deliberately indistinguishable at this step.
    a, b = t["gt"]
    kind, donor, value, length = truth[pair(a, b)]
    if kind != "gather":
        return int(not rule)
    if not rule:
        return 0
    return agreement(
        kind, value, length, [rule[0], (a, b)[rule[1]], None, rule[2]], donor
    ).get("three", 0)


def label(a, b, c, w):
    if c is None:
        if a != w:
            raise ValueError("Unsupported change")
        return "unavailable"
    if a:
        return "correct_retained" if w else "lost"
    if w:
        return "corrected"
    return "typed_possible" if b else "extra_possible" if c else "none_correct"


def audit(row, g, n, truth):
    proof = n["proof"]["initial"]
    obj = row["entries"][row["owners"]["separate"]]["drawing"]["geometry"]
    lookup = {pair(*op[1:3]): i for i, op in enumerate(proof["ops"])}
    third = {}
    for b in row["support"]:
        if "program" in b["choices"]:
            third.update(zip(b["ids"], b["choices"]["program"]["third"], strict=True))
    base, trial = [set(g["scores"][k]["exclusions"]) for k in ("separate", "program")]
    seen = set()
    entries = []
    for j, (s, t) in enumerate(
        zip(obj["stitches"], proof["correspondence"], strict=True)
    ):
        if t["source"] == "unmatched":
            continue
        z = lookup[pair(*s[:2])]
        if z in seen or proof["ops"][z][0] != t["type"]:
            raise ValueError("Mismatched independent operations")
        seen.add(z)
        x, y, w = [row["rules"][k][j] for k in ("separate", "no_ease", "program")]
        a, b, p = [recover(t, truth, u) for u in (x, y, w)]
        c = recover(t, truth, third[j]) if j in third else None
        if p not in (a, b, c):
            raise ValueError("New candidate")
        entries.append(
            {
                "j": j,
                "group": label(a, b, c, p),
                "kind": t["type"],
                "changed": int(x != w),
                "before": a,
                "after": p,
                "third_only": int(c == 1 and not a and not b),
                "third_used": int(c == 1 and not a and not b and p),
                "excluded": int(z in base),
                "removed": int(z in base - trial),
                "new": int(z in trial - base),
            }
        )
    if len(seen) != g["matched"]:
        raise ValueError("Missed addresses")
    for k, side in (("separate", "before"), ("program", "after")):
        r = g["scores"][k]["rules"]
        if (
            sum(e[side] for e in entries)
            != g["matched"] - r["actual"] - r["spurious"] + r["three"]
        ):
            raise ValueError("Changed agreement definition")
    return entries


def tables(rows):
    counts = {}
    for r in rows:
        for e in r["entries"]:
            c = counts.setdefault((e["group"], e["kind"], e["changed"]), Counter())
            c["matched"] += 1
            c.update(
                {
                    k: v
                    for k, v in e.items()
                    if k not in ("group", "kind", "changed", "j")
                }
            )
    if sum(c["matched"] for c in counts.values()) != 10138:
        raise ValueError("Wrong cohort")
    return {
        "consensus_audit.csv": [
            {
                "group": a,
                "kind": b,
                "changed": d,
                **{
                    k: c[k]
                    for k in (
                        "matched",
                        "before",
                        "after",
                        "third_only",
                        "third_used",
                        "excluded",
                        "removed",
                        "new",
                    )
                },
            }
            for (a, b, d), c in sorted(counts.items())
        ]
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m, g, n = [v[0] for v in src.values()]
    if not (
        h["bundle_consensus_grade"]
        == "05c9a54d73a2c27c051b075b171cc78ad3364d25a041e8a15dc5fa32f30eb598"
        and h["neutral_grade"] == NEUTRAL == g["sources"]["neutral_grade"]
        and h["bundle_consensus"] == g["sources"]["bundle_consensus"]
        and digest(paired / "paired.json") == m["paired"] == n["paired"]
        and n["refs"] == digest(refs)
    ):
        raise ValueError("Source drift")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": {
            **g["helpers"],
            **signature((*FILES.values(), "compare_visible_repairs")),
        },
    }
    out = root / "consensus_audit"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different public results")
        print("Verified opportunities")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        a, b, c = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if any(b["input"][k] != sig[k] for k in ("bundle_consensus", "neutral_grade")):
            raise ValueError("Different cases")
        entries = audit(a, b, c, expected(*reference(truth[i - 1])))
        rows.append({"rank": i, "input": sig, "entries": entries})
    seal(out, stamp, rows, first, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
