"""Grade simultaneous panel and seam predictions after sealing all 500 image predictions."""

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
from predict_panel_blocks import METHODS, PARENT, PLAN
from predict_stitch_program import digest
from score_coupled_images import cohort
from score_rule_recovery import expected
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval

SEALED = "3df564eb9a2306a7a05de0da3e2976896485b1be27926f63a35140ad78947b6e"
PREVIOUS = "7d7b74bbe355c4c44ac8d7643adb07ae940fc2883eb3f918a65372272aaeeb00"
STAGES = ("incidence", "oriented", "exact", "kind", "donor", "full")
MAIN = "block"


def evaluate(ref, pred, prior, old):
    truth = expected(*reference(ref))
    geom = structure(json.loads(ref["geometry_text"]))
    target = rings(annotated(geom, truth=truth), True)
    initial = prior["runs"]["typed"]["initial"]
    out = {}
    plans = {
        "original": prior["original"],
        "typed_initial": initial,
        "typed_revised": prior["runs"]["typed"]["revised"],
        **pred["plans"],
    }
    for key, v in plans.items():
        same = v.get("picks") == initial.get("picks")
        z = tally(v, geom, initial.get("actions"))
        s = (
            grade(named(v), v["operations"], truth, target, True)
            if "actions" in v
            else {"level": 0, "target": len(truth), "full_rule": 0, "three": 0}
        )
        if (s["level"] > 0) != bool(z["oriented"]):
            raise ValueError("Ordered comparison drift")
        r = {
            **{k: z[k] for k in ("valid", "incidence", "oriented", "exact")},
            "kind": int(s["level"] >= 2),
            "donor": int(s["level"] >= 3),
            "full": int(s["level"] == 4),
            "named": s["full_rule"],
            "hits": s["three"],
            "target": s["target"],
            "structure_changed": int(not same),
            "operation_only": int(
                same and v.get("operations") != initial.get("operations")
            ),
        }
        if key in old["results"] and any(
            v != old["results"][key][k]
            for k, v in r.items()
            if k not in ("structure_changed", "operation_only")
        ):
            raise ValueError("Frozen baseline drift")
        out[key] = r
    return out


def activation(pred):
    a, b = pred["plans"]["block"], pred["plans"]["random"]
    a_score, b_score, _ = np.frombuffer(
        bytes.fromhex(pred["scores"]), dtype="<f4"
    ).reshape(3, -1)
    diff = np.abs(a_score - b_score)
    if not np.isfinite(diff).all() or float(np.max(diff)) != pred["difference"]:
        raise ValueError("Score drift")
    return {
        "swapped": pred["moved"],
        "different_scores": int(np.any(diff > 1e-5)),
        "different_structure": int(a.get("picks") != b.get("picks")),
        "different_commands_only": int(
            a.get("picks") == b.get("picks")
            and a.get("operations") != b.get("operations")
        ),
    }


def tables(rows, first):
    counts = []
    activity = []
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
        activity.append(
            {
                "support": tag,
                "n": len(group),
                **{
                    k: sum(r["activity"][k] for r in group)
                    for k in group[0]["activity"]
                },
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
    out = {"panel_blocks.csv": counts, "panel_blocks_changes.csv": activity}
    if not first:
        out["panel_blocks_effects.csv"] = effects
    return out


def run(root, paired, refs, first, published):
    private(root)
    sources = {
        "masked_draw": "predict_masked_plans",
        "masked_grade": "grade_masked_plans",
        "panel_block_draw": "predict_panel_blocks",
    }
    src = {k: inputs(root / k, "all", v) for k, v in sources.items()}
    seals = {k: digest(root / k / "all/done.json") for k in src}
    old = src["masked_grade"][0]
    current = src["panel_block_draw"][0]
    if (
        seals["panel_block_draw"] != SEALED
        or seals["masked_grade"] != PREVIOUS
        or current["plan"] != digest(PLAN)
        or not old["paired"] == current["paired"] == digest(paired / "paired.json")
        or old["refs"] != digest(refs)
        or not old["inputs"]["masked_draw"]
        == seals["masked_draw"]
        == current["parent"]
        == PARENT
        or current["methods"] != list(METHODS)
    ):
        raise ValueError("Wrong study")
    record = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "helpers": signature(
            (
                *sources.values(),
                "grade_interval_neighbors",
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
        prior, case, pred = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not case["input"]["masked_draw"] == ids["masked_draw"] == pred["input"]:
            raise ValueError("Wrong case")
        rows.append(
            {
                "rank": i,
                "input": ids,
                "group": case["group"],
                "novel": case["novel"],
                "unseen": case["unseen"],
                "results": evaluate(truth[i - 1], pred, prior, case),
                "activity": activation(pred),
            }
        )
    out = root / "panel_block_grade"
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
