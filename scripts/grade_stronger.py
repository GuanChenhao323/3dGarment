"""Independently rematch the stronger fit, including all fourteen selected losses."""

import argparse
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_contour_covariance import METRICS, addresses, breakdown, contrast, reason
from compare_vertex_transfer import inputs
from diagnose_covariance_lengths import GRADE
from draw_port_stream import checked
from draw_stronger import PLAN, SOURCE
from grade_contour_covariance import LOCK, gate
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare, grade
from seam_fragments import signature
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact, expand

PARENTS = {
    "stronger": "draw_stronger",
    "covariance_grade": "grade_contour_covariance",
    "contour_covariance": "contour_covariance",
    "typed_construction_grade": "grade_typed_construction",
    "draw": "draw_conditional_links",
    "covariance_replay": "replay_covariance_losses",
}
RECEIPTS = {
    "stronger": "34ea4abc208b00a849698bb8a24075e955e2cfe9b3800e55b242245cdc82ae99",
    "covariance_grade": GRADE,
    "contour_covariance": SOURCE,
    "typed_construction_grade": LOCK["typed_construction_grade"],
    "covariance_replay": "2b5e2384e87cf11b9dc4682fabf539d2e1d7c77d25874a6d5314c81f5200298b",
}
SUPPORT = {"all": 500, "remaining": 486, "selected": 14, "unseen": 111, "novel": 42}
BASE = ("no_ease", "full")


def evaluate(d, c, b, ref):
    gt, truth = reference(ref)
    z, t, p = grade(d, gt, truth, None)
    free = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]["geometry"]
    if free["stitches"] != c["drawings"]["no_ease"]["geometry"]["stitches"]:
        raise ValueError("Stitch drift")
    motion = passed = own = n = 0
    if p is not None:
        if free["stitches"] != d["geometry"]["stitches"]:
            raise ValueError("Address drift")
        n = len(free["stitches"])
        motion = round(
            1000 * displacement(parse_output(compact(free), "geometry")[0], p)
        )
        own = len(compare(p, expand(d["geometry"], c["rules"])))
        passed = int(not own)
    keys = (
        "valid",
        "cut_fail",
        "complete",
        "clean",
        "iou_ppm",
        "f1_ppm",
        "matched",
        "over",
    )
    return {
        **{k: z[k] for k in keys},
        "safe": z["complete"] * (1 - z["cut_fail"]),
        "rejected": 1 - z["valid"],
        "predicted": n,
        "target": len(gt.stitches),
        "missing": len(gt.stitches) - z["matched"],
        "unmatched": n - z["matched"],
        "own_pass": passed,
        "own_bad": own,
        "motion_um": motion,
    }, t


def rowsummary(rows):
    summary = []
    flows = []
    effects = []
    totals = {}
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Incomplete population")
        info = {"support": tag, "n": n}
        totals[tag] = {}
        for arm in (*BASE, "strong", "diagonal", "isotropic"):
            v = [r["scores"][arm] for r in part]
            z = {m: sum(x[m] for x in v) for m in v[0]}
            totals[tag][arm] = z.copy()
            if arm in ("diagonal", "isotropic"):
                continue
            for m in ("iou_ppm", "f1_ppm"):
                z[m + "_sum"] = z[m]
                z[m] = round(z[m] / n)
            z["max_um"] = max(x["motion_um"] for x in v)
            z["motion_um"] = round(z["motion_um"] / z["valid"]) if z["valid"] else -1
            summary.append({**info, "arm": arm, **z})
        for k in BASE:
            # breakdown expects its comparison arm under the key 'full'.
            audit = [
                {
                    "pairs": r["pairs"],
                    "changes": {"base": r["flow"][k]},
                    "scores": {"base": r["scores"][k], "full": r["scores"]["strong"]},
                }
                for r in part
            ]
            flows.append({**info, "vs": k, **breakdown(audit, "base")})
            if tag not in ("all", "remaining"):
                continue
            x = np.array(
                [
                    [
                        (r["scores"]["strong"][m] - r["scores"][k][m])
                        / (1e6 if m.endswith("_ppm") else 1)
                        for m in METRICS
                    ]
                    for r in part
                ]
            )
            for j, (m, ci, b) in enumerate(
                zip(
                    METRICS,
                    interval(x),
                    cluster([r["label"] for r in part], x),
                    strict=True,
                )
            ):
                effects.append(
                    {
                        **info,
                        "vs": k,
                        "metric": m,
                        "higher": int(sum(x[:, j] > 0)),
                        "lower": int(sum(x[:, j] < 0)),
                        "delta_ppm": int(ci[0]),
                        "lo_ppm": int(ci[1]),
                        "hi_ppm": int(ci[2]),
                        "groups": b["groups"],
                        "positive": b["positive"],
                        "negative": b["negative"],
                        "group_lo_ppm": b["lo_ppm"],
                        "group_hi_ppm": b["hi_ppm"],
                    }
                )
    gains = sum(
        r["scores"]["strong"]["safe"] > r["scores"]["no_ease"]["safe"]
        for r in rows
        if "unseen" in r["tags"]
    )
    a, t = totals["all"], totals["remaining"]
    flags = gate({**a, "full": a["strong"]}, gains)
    flags.pop("advance")
    flags["remaining_no_ease"] = int(t["strong"]["clean"] >= t["no_ease"]["clean"])
    flags["remaining_full"] = int(t["strong"]["clean"] > t["full"]["clean"])
    flags["advance"] = int(all(flags.values()))
    return {
        "strong_scores.csv": summary,
        "strong_addresses.csv": flows,
        "strong_effects.csv": effects,
        "strong_gate.csv": [flags],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", v) for k, v in PARENTS.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["stronger"][0]
    previous = src["covariance_grade"][0]
    shared = inputs(root / "cone_grade", "all", "grade_cone")[0]
    if not (
        all(h[k] == v for k, v in RECEIPTS.items())
        and m["plan"] == digest(PLAN)
        and m["sources"]["draw"] == previous["sources"]["draw"] == h["draw"]
        and shared["paired"]
        == digest(paired / "paired.json")
        == src["contour_covariance"][0]["paired"]
        and shared["refs"] == digest(refs)
    ):
        raise ValueError("Changed sources")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": m["plan"],
        "sources": h,
        "helpers": {
            **previous["helpers"],
            **m["helpers"],
            **signature(
                (
                    *PARENTS.values(),
                    "compare_contour_covariance",
                    "cluster_plan_rules",
                    "check_plan_evidence",
                    "summarize_visual_mates",
                    "diagnose_covariance_lengths",
                )
            ),
        },
    }
    out = root / "strong_grade"
    if published:
        old, f = inputs(out, "all", Path(__file__).stem)
        data = rowsummary([checked(out, f, i) for i in range(1, 501)])
        if old != meta or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed report")
        print("Verified stronger fit")
        return
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items() if name in f}
        strong, r, c, old, b = [
            checked(root / k, src[k][1], i) for k in PARENTS if k != "covariance_replay"
        ]
        if not (
            strong["input"]["draw"] == r["input"]["draw"] == sig["draw"]
            and strong["input"]["contour_covariance"]
            == r["input"]["contour_covariance"]
            == sig["contour_covariance"]
            and r["input"]["typed_construction_grade"]
            == sig["typed_construction_grade"]
        ):
            raise ValueError("Mismatched row")
        selected = bool(
            r["scores"]["no_ease"]["clean"] and reason(r["scores"]["full"]) == "length"
        )
        if selected != ("covariance_replay" in sig):
            raise ValueError("Wrong selection")
        if selected:
            replay = checked(
                root / "covariance_replay", src["covariance_replay"][1], i
            )["arms"]["w16_n4"]
            if any(replay[k] != strong[k] for k in ("drawing", "costs")):
                raise ValueError("Inconsistent with failure replay")
        z, tr = evaluate(strong["drawing"], c, b, truth[i - 1])
        stitches = c["drawings"]["no_ease"]["geometry"]["stitches"]
        if z["target"] != r["scores"]["full"]["target"]:
            raise ValueError("Wrong target")
        current = addresses(stitches, tr)
        if sum(v[1] for v in current if v is not None) != z["over"]:
            raise ValueError("Bad correspondence")
        flows = {
            k: dict(contrast(addresses(stitches, r["traces"][k]), current))
            for k in BASE
        }
        rows.append(
            {
                "rank": i,
                "input": sig,
                "label": old["exact"],
                "tags": [*r["tags"], "selected" if selected else "remaining"],
                "scores": {**r["scores"], "strong": z},
                "trace": tr,
                "pairs": len(stitches),
                "flow": flows,
            }
        )
        if i % 50 == 0:
            print("graded", i, flush=True)
    seal(out, meta, rows, first, {} if first else rowsummary(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
