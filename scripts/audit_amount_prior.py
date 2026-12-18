"""Replay the prior control and attribute losses of the unexecuted reach filter."""

import argparse
import json
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from execute_amount_prior import PLAN, PRED
from fit_program_numbers import addresses, load
from grade_program_peers import LOOK, grade, study
from paired_controls import references
from paired_program_peers import archive, operations
from predict_stitch_program import digest
from program_peer_tables import FIELDS
from reachable_amount_decoder import FIT, attainable
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature

from sewable.gen.stitch_program import compact

EXEC = "58167344a03ba84112bf06fb0d3090f56d396f1a94add97a227c7e6b8ba2504f"
SCORED = "7b1daf9496668408e908a7719086cbf590b7d155199602daf156b75c547a3bfe"
FLAGS = (
    "emitted",
    "prior",
    "reach",
    "supported",
    "removed",
    "exact_blocked",
    "disjoint",
    "prior_lost",
    "prior_gained",
    "lost_removed",
    "lost_disjoint",
    "lost_empty",
    "lost_exact",
    "lost_prior_blocked",
)


def compatible(kind, t, length, bands):
    # The smallest achievable ratio is d/(R+eps); the largest D/(r-eps).
    # Ease only imposes a lower bound on the requested allowance.
    (d, D), (r, R) = bands
    eps = 3.000001
    delta = (t + int(kind == "ease")) * 3 / length if length else float("inf")
    if kind == "ease":
        return r - D <= eps and max(0, t - delta, d / (R + eps) - 1) <= min(
            0.5, t + delta
        )
    if kind != "gather":
        raise ValueError("Unknown request")
    high = D / (r - eps) if r > eps else float("inf")
    return max(1.1, t - delta, d / (R + eps)) <= min(t + delta, high)


def diagnostics(op, t, length, row, values):
    kind = op[0]
    bands = row["bands"]
    if op[3] != row["values"]["emitted"]:
        raise ValueError("Prediction drift")
    h = {
        k: agreement(kind, t, length, [*op[:3], row["values"][k]], tuple(op[1]))[
            "three"
        ]
        for k in ("emitted", "prior", "reach")
    }
    right = np.abs(values - t) * length / (t + int(kind == "ease")) <= 3
    keep = attainable(kind, values, bands)
    if bool(keep.any()) == ("reach" in row["empty"]):
        raise ValueError("Support drift")
    removed = int(right.any() and not (right & keep).any())
    disjoint = int(not compatible(kind, t, length, bands))
    blocked = int(not attainable(kind, t, bands))
    if disjoint and not blocked:
        raise ValueError("Bounds inconsistent")
    loss = int(h["prior"] > h["reach"])
    return {
        **h,
        "kind": kind,
        "supported": int(right.any()),
        "removed": removed,
        "disjoint": disjoint,
        "exact_blocked": blocked,
        "prior_lost": loss,
        "prior_gained": int(h["reach"] > h["prior"]),
        "lost_removed": loss * removed,
        "lost_disjoint": loss * disjoint,
        "lost_empty": loss * int(not keep.any()),
        "lost_exact": loss * blocked,
        "lost_prior_blocked": loss
        * int(not attainable(kind, row["values"]["prior"], bands)),
    }


def trace(text, item, old, target, pred, table):
    if "invalid" in item:
        return []
    obj = json.loads(text)
    ops = operations(item, "emitted")
    by = {compact(pair(*op[1:3])): op for op in ops}
    labels = expected(*target)
    links = old["proof"]["program"]["initial"]
    keys = {k: q for k, v, q in addresses(obj, ops)}
    rows = []
    for stitch, l in zip(obj["stitches"], links, strict=True):
        if l["source"] != "gt_match":
            continue
        a, b = stitch[:2]
        u, v = l["gt"]
        kind, donor, t, length = labels[pair(u, v)]
        k = compact(pair(a, b))
        if kind == "seam_equal" or by[k][:2] != [kind, a if tuple(u) == donor else b]:
            continue
        r = pred[k]
        values = table[keys[k][r["level"]]]
        rows.append({"key": k, **diagnostics(by[k], t, length, r, values)})
    return rows


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Wrong cohort")
    out = []
    pairs = []
    for tag in ("all", "new", "hit", "solved", "reach_loss"):
        g = [r for r in rows if tag in r["tags"]]
        for m in ("emitted", "prior"):
            z = {k: sum(r["scores"][m][k] for r in g) for k in FIELDS}
            out.append({"support": tag, "method": m, "n": len(g), **z})
        for k in ("full_rule", "verified", "joint", "own", "t1_fail", "t2"):
            diff = [r["scores"]["prior"][k] - r["scores"]["emitted"][k] for r in g]
            pairs.append(
                {
                    "support": tag,
                    "measure": k,
                    "n": len(g),
                    "gain": diff.count(1),
                    "loss": diff.count(-1),
                }
            )
    a, b = out[:2]
    if (
        a["joint"] != 64
        or b["full_rule"] != 71
        or a["generation_rejected"] != 32
        or out[2]["n"] != 4
    ):
        raise ValueError("Original grade changed")
    retain = int(
        b["joint"] > a["joint"]
        and all(b[k] >= a[k] for k in ("verified", "iou_ppm", "f1_ppm"))
    )
    diag = []
    for tag in ("all", "roles", "reach_loss"):
        for kind in ("all", "ease", "gather"):
            group = [
                [v for v in r["trace"] if kind in ("all", v["kind"])]
                for r in rows
                if tag in r["tags"]
            ]
            totals = {k: sum(x[k] for g in group for x in g) for k in FLAGS}
            diag.append(
                {
                    "support": tag,
                    "kind": kind,
                    "n": sum(map(len, group)),
                    **totals,
                    **{
                        k + "_designs": sum(any(x[k] for x in g) for g in group)
                        for k in ("removed", "disjoint", "prior_lost", "prior_gained")
                    },
                }
            )
    if (
        diag[0]["prior"] - diag[0]["emitted"] != 30
        or diag[0]["reach"] - diag[0]["prior"] != 1
    ):
        raise ValueError("Numerical attribution drift")
    return {
        "prior_execution.csv": out,
        "prior_execution_pairs.csv": pairs,
        "prior_execution_gate.csv": [{"retain": retain}],
        "amount_filter_audit.csv": diag,
    }


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    base = root / "prior_exec"
    b = root / "number_decode"
    src = [
        (base, "execute_amount_prior", EXEC),
        (b, "reachable_amount_decoder", PRED),
        (b / "grade", "grade_reachable_amounts", SCORED),
    ]
    idx = [inputs(p, "all", s) for p, s, h in src]
    if (
        any(digest(p / "all/done.json") != h for p, s, h in src)
        or digest(root / "number_fit/all/done.json") != FIT
        or digest(PLAN) != idx[0][0]["plan"]
    ):
        raise ValueError("Changed inputs")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "refs": digest(refs),
        "lookup": LOOK,
        "sources": [h for p, s, h in src],
        "helpers": {
            **idx[0][0]["helpers"],
            **idx[2][0]["helpers"],
            **signature(
                (
                    "execute_amount_prior",
                    "grade_program_peers",
                    "trace_paired_policy_disagreement",
                    "program_peer_tables",
                    "rematch_coupled_images",
                )
            ),
        },
    }
    out = base / "grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed result")
        print("Verified execution and reach diagnostics")
        return
    table = {
        k: np.asarray([v for v, n in a])
        for k, a in load(val.parent / "paired", root).items()
    }
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        sig = [f[name] for a, f in idx]
        p, v, control = [
            checked(path, f, i) for (path, s, h), (a, f) in zip(src, idx, strict=True)
        ]
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        item = d["drawings"]["program"]
        case = cases[i - 1]
        if (
            d["design"] != case["design_id"]
            or p["input"] != [df[name], sig[1]]
            or control["input"][::2] != [sig[1], lf[name]]
        ):
            raise ValueError("Wrong design")
        target = reference(targets[case["garment_id"]])
        text = texts[i - 1]
        result = grade(i, text, item, old, p, target)
        scores = result["scores"]
        owner = p["owners"].get("prior", "emitted")
        scores = {"emitted": scores["emitted"], "prior": scores[owner]}
        prev = control["scores"]
        for m, s in scores.items():
            if not s["solver_failed"] and (
                s["correct"] != prev[m]["correct"] or s["full_rule"] != prev[m]["full"]
            ):
                raise ValueError("Changed instruction")
        tags = control["tags"].copy()
        if prev["prior"]["full"] > prev["emitted"]["full"]:
            tags.append("new")
        if prev["reach"]["full"] < prev["prior"]["full"]:
            tags.append("reach_loss")
        records = trace(text, item, old, target, v["pred"], table)
        for m in ("emitted", "prior", "reach"):
            if sum(x[m] for x in records) != prev[m]["ease"] + prev[m]["gather"]:
                raise ValueError("Wrong population")
        return {
            "input": [df[name], lf[name], *sig],
            "tags": tags,
            "scores": scores,
            "proofs": result["proofs"],
            "trace": records,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
