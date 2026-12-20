"""Evaluate the frozen occupancy policies without exposing reference targets at decode time."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import shape, tally
from grade_joint_commands import interval, readers
from grade_typed_links import METRICS, SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from plan_occupancy_tree import ARMS, FROZEN, PLAN, SEALED
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from trace_command_transfer import LABELS, SOURCES

FIELDS = (
    "valid",
    "panels",
    "external",
    "stitches",
    "both",
    "incidence",
    "oriented",
    "exact",
    "kind",
    "donor",
    "full",
    "exact_full",
)
EFFECTS = (
    "panels",
    "external",
    "stitches",
    "incidence",
    "oriented",
    "exact",
    "donor",
    "full",
    "exact_full",
)


def count_external(data):
    return len({tuple(sorted((a, b))) for (a, _), (b, _), _ in data[1] if a != b})


def evaluate(pred, old, ref):
    target = structure(json.loads(ref["geometry_text"]))
    a = annotated(target, truth=expected(*reference(ref)))
    goals = {s: rings(a, s) for s in (True, False)}
    plans = pred["plans"]
    base = plans["base"]
    if set(plans) != set(ARMS):
        raise ValueError("Missing plan")
    result = {}
    cache = {}
    for k in ARMS:
        v = plans[k]
        key = json.dumps([v.get(f) for f in ("actions", "slots", "operations", "mode")])
        if key not in cache:
            t = tally(v, target, base["actions"])
            if t["valid"] and v.get("mismatch"):
                raise ValueError("Incomplete cover")
            cache[key] = {**{j: t[j] for j in METRICS}, **readers(v, goals, t)}
        verdict = cache[key]
        if k == "base" and verdict != old["runs"]["1212"]["typed_base"]:
            raise ValueError("Baseline drift")
        valid = bool(verdict["valid"])
        ext = int(
            valid and count_external(shape(v["actions"])) == count_external(target)
        )
        if verdict["incidence"] and not ext:
            raise ValueError("External pair discrepancy")
        picks = v.get("picks", [])
        result[k] = {
            **verdict,
            "external": ext,
            "changed": int(valid and base["actions"] != v["actions"]),
            "occupancy": int(
                valid and list(map(bool, picks)) != list(map(bool, base["picks"]))
            ),
            "roster": int(valid and base["slots"] != v["slots"]),
            "failure": int("failure" in v),
        }
    return {**{k: old[k] for k in LABELS}, "runs": result}


def tables(rows, first):
    counts = []
    deltas = []
    for sub, n in {**SUPPORT, "countmiss": 76}.items():
        g = [
            r
            for r in rows
            if sub == "all"
            or (
                r["unseen"] and not r["runs"]["base"]["stitches"]
                if sub == "countmiss"
                else r[sub]
            )
        ]
        if not first and len(g) != n:
            raise ValueError("Cohort drift")
        if not g:
            continue
        for k in ARMS:
            z = [r["runs"][k] for r in g]
            counts.append(
                {
                    "subset": sub,
                    "arm": k,
                    "n": len(g),
                    **{
                        j: sum(t[j] for t in z)
                        for j in (*FIELDS, "changed", "roster", "occupancy", "failure")
                    },
                }
            )
        if first:
            continue
        for k in ARMS:
            if k == "local":
                continue
            x = np.array(
                [[r["runs"]["local"][m] - r["runs"][k][m] for m in EFFECTS] for r in g]
            )
            ng, (lo, hi) = interval(x, [r["group"] for r in g])
            for j, m in enumerate(EFFECTS):
                deltas.append(
                    {
                        "subset": sub,
                        "n": len(g),
                        "groups": ng,
                        "control": k,
                        "metric": m,
                        "gain": int((x[:, j] > 0).sum()),
                        "loss": int((x[:, j] < 0).sum()),
                        "net": int(x[:, j].sum()),
                        "pp": round(100 * x[:, j].mean(), 4),
                        "lo": round(lo[j], 4),
                        "hi": round(hi[j], 4),
                    }
                )
    return {
        "occupancy_counts.csv": counts,
        **({"occupancy_effects.csv": deltas} if deltas else {}),
    }


def run(root, paired, refs, first, published):
    private(root)
    part = "first" if first else "all"
    src = root / "occupancy_tree"
    a, idx = inputs(src, "all", "plan_occupancy_tree")
    name, script, h = SOURCES[1]
    old = root / name
    m, prior = inputs(old, "all", script)
    if not (
        digest(old / "all/done.json") == h
        and m["refs"] == digest(refs)
        and m["paired"] == a["paired"] == digest(paired / "paired.json")
        and a["base"] == FROZEN[0]
        and a["donors"] == SEALED
        and a["plan"] == digest(PLAN)
    ):
        raise ValueError("Wrong sources")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                "plan_occupancy_tree",
                "grade_joint_commands",
                "grade_typed_links",
                "grade_conditional_links",
                "audit_ordered_instructions",
                "trace_command_transfer",
                "score_stitch_program",
                "score_rule_recovery",
                "score_anonymous_beam",
                "score_prefix_beam",
                "audit_sewn_order",
                "audit_realized_graphs",
                "compare_vertex_transfer",
                "stitch_topology",
                "score_coupled_images",
                "draw_port_stream",
                "marginal_draw",
            )
        ),
        "plan": a["plan"],
        "paired": a["paired"],
        "refs": m["refs"],
        "prior": h,
        "draw": digest(src / "all/done.json"),
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        file = f"case_{i:03d}.json"
        r = checked(src, idx, i)
        b = checked(old, prior, i)
        rows.append(
            {
                "rank": i,
                "input": [idx[file], prior[file]],
                **evaluate(r, b, truth[i - 1]),
            }
        )
    data = tables(rows, first)
    out = root / "occupancy_grade"
    if not published:
        seal(out, stamp, rows, first, data)
    meta, index = inputs(out, part, Path(__file__).stem)
    if meta != stamp:
        raise ValueError("Protocol drift")
    for r in rows:
        if checked(out, index, r["rank"]) != {
            **r,
            "source": digest(out / "protocol.json"),
        }:
            raise ValueError("Changed verdict")
    for file, t in data.items():
        p = out / part / file
        if (
            p.read_bytes() != render(t)
            or published
            and (Path("reports") / file).read_bytes() != render(t)
        ):
            raise ValueError("Table drift")
        print(file, digest(p))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
