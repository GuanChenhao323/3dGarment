"""Grade masked planning after sealing all 500 image predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated, rings
from audit_realized_graphs import named
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import tally
from grade_interval_neighbors import grade
from grade_typed_links import SUPPORT
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_masked_plans import ARMS, PLAN

SEALED = "ba7ff86377b34e185c27fb37afc060b2a192211147b9716ed12035ac54536b0e"
PREVIOUS = "7d4a4586499b714bbd44a48255a877076a1b5bde4f978a2f0353ec409e2d8c94"
STAGES = ("incidence", "oriented", "exact", "kind", "donor", "full")
MAIN = "typed_revised"


def evaluate(ref, pred, old):
    truth = expected(*reference(ref))
    geom = structure(json.loads(ref["geometry_text"]))
    target = rings(annotated(geom, truth=truth), True)
    out = {}
    for arm in ("original", *ARMS):
        initial = (
            pred["original"] if arm == "original" else pred["runs"][arm]["initial"]
        )
        reader = "mode" if arm == "marginal" else "operations"
        for step in ("initial",) if arm == "original" else ("initial", "revised"):
            v = initial if step == "initial" else pred["runs"][arm][step]
            same = v.get("picks") == initial.get("picks")
            changed_op = bool(same and v.get(reader) != initial.get(reader))
            z = tally(v, geom, initial.get("actions"))
            if "actions" in v:
                s = grade(named(v), v[reader], truth, target, True)
            else:
                s = {
                    **dict.fromkeys(
                        ("level", "pred", "three", "match", "side", "full_rule"), 0
                    ),
                    "target": len(truth),
                }
            if (s["level"] > 0) != bool(z["oriented"]):
                raise ValueError("Inconsistent ordered check")
            if arm == "original" and s != old["results"]["typed_1212"]["original"]:
                raise ValueError("Original grade drift")
            key = arm if arm == "original" else arm + "_" + step
            out[key] = {
                "valid": z["valid"],
                "incidence": z["incidence"],
                "oriented": z["oriented"],
                "exact": z["exact"],
                "kind": int(s["level"] >= 2),
                "donor": int(s["level"] >= 3),
                "full": int(s["level"] == 4),
                "named": s["full_rule"],
                "hits": s["three"],
                "target": s["target"],
                "structure_changed": int(not same),
                "operation_only": int(changed_op),
            }
    return out


def tables(rows, first):
    counts = []
    effects = []
    keys = list(rows[0]["results"])
    for tag, n in SUPPORT.items():
        group = [r for r in rows if tag == "all" or r[tag]]
        if not first and len(group) != n:
            raise ValueError("Unexpected support")
        if not group:
            continue

        def series(k, s, g=group):
            return np.array([r["results"][k][s] for r in g], dtype=int)

        for k in keys:
            totals = {f: int(series(k, f).sum()) for f in group[0]["results"][k]}
            counts.append(
                {
                    "support": tag,
                    "method": k,
                    "n": len(group),
                    **totals,
                    "rejected": len(group) - totals["valid"],
                }
            )
        if first:
            continue
        pairs = [(k, s) for k in keys if k != MAIN for s in STAGES]
        delta = np.stack([series(MAIN, s) - series(k, s) for k, s in pairs], 1)
        groups = cluster([r["group"] for r in group], delta)
        for (control, stage), d, ci, z in zip(
            pairs, delta.T, interval(delta), groups, strict=True
        ):
            effects.append(
                {
                    "support": tag,
                    "control": control,
                    "stage": stage,
                    "n": len(group),
                    "gain": int((d == 1).sum()),
                    "loss": int((d == -1).sum()),
                    "delta_ppm": int(ci[0]),
                    "lo_ppm": int(ci[1]),
                    "hi_ppm": int(ci[2]),
                    "groups": z["groups"],
                    "cluster_lo": z["lo_ppm"],
                    "cluster_hi": z["hi_ppm"],
                }
            )
    out = {"masked_plans.csv": counts}
    if not first:
        out["masked_effects.csv"] = effects
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "interval_grade": "grade_interval_neighbors",
        "masked_draw": "predict_masked_plans",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    old = src["interval_grade"][0]
    current = src["masked_draw"][0]
    if (
        seals["masked_draw"] != SEALED
        or seals["interval_grade"] != PREVIOUS
        or current["plan"] != digest(PLAN)
        or not old["paired"] == current["paired"] == digest(paired / "paired.json")
        or old["refs"] != digest(refs)
        or old["inputs"]["typed_draw"] != current["original"]
    ):
        raise ValueError("Wrong study")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "train_masked_plans",
                "grade_conditional_links",
                "score_prefix_beam",
                "audit_ordered_instructions",
                "audit_realized_graphs",
                "score_coupled_images",
                "score_rule_recovery",
                "score_stitch_program",
                "cluster_plan_rules",
                "summarize_visual_mates",
                "marginal_draw",
            )
        ),
        "inputs": seals,
        "paired": old["paired"],
        "refs": old["refs"],
    }
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        ids = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        case, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if case["input"]["typed_draw"] != pred["input"]:
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "group": case["group"],
                "novel": case["novel"],
                "unseen": case["unseen"],
                "results": evaluate(truth[i - 1], pred, case),
            }
        )
    out = root / "masked_grade"
    data = tables(rows, first)
    if not published:
        seal(out, record, rows, first, data)
    part = "first" if first else "all"
    check, saved = inputs(out, part, Path(__file__).stem)
    if check != record or any(
        checked(out, saved, r["rank"]) != {**r, "source": digest(out / "protocol.json")}
        for r in rows
    ):
        raise ValueError("Different case")
    for k, table in data.items():
        path = out / part / k
        if (
            render(table) != path.read_bytes()
            or published
            and render(table) != Path("reports", k).read_bytes()
        ):
            raise ValueError("Different summary")
        print(k, digest(path))
    print(digest(out / part / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        g.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
