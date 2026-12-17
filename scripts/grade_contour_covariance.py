"""Remeasure blind proposals against independent geometry and sewing declarations."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from contour_covariance import ARMS, PLAN, SOURCE
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort, displacement
from score_stitch_program import parse_output, reference
from score_stitch_vertex import compare, grade
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand

FILES = {
    "contour_covariance": "contour_covariance",
    "draw": "draw_conditional_links",
    "typed_construction": "draw_typed_construction",
    "typed_construction_grade": "grade_typed_construction",
    "full_incidence": "full_incidence",
}
LOCK = {
    "contour_covariance": "4e12a133ede3b92853dc57afa48156dd90a203a68e8a60f663f48fb923acbdda",
    "typed_construction": SOURCE,
    "typed_construction_grade": "b617f677f3075f88092262ca665cb529bab419886004ad205353f5ba9c468c4e",
    "full_incidence": "682f12dc96af18d2d467a70a0c8d07865c7a533e1c7a918dd1c5e8ee56408569",
}
SUPPORT = {"all": 500, "unseen": 111, "novel": 42}
MEASURES = (
    "complete",
    "safe",
    "clean",
    "cut_fail",
    "matched",
    "missing",
    "unmatched",
    "over",
    "iou_ppm",
    "f1_ppm",
    "own_pass",
    "motion_um",
)


def evaluate(items, sig, ref):
    row, b, old, g, top = items
    if not (
        row["input"]["draw"] == sig["draw"] == g["input"]["draw"]
        and row["input"]["typed_construction"]
        == sig["typed_construction"]
        == g["input"]["typed_construction"]
        and row["input"]["plans"] == top["input"][0] == b["input"]
        and g["input"]["topology"] == top["input"][1]
    ):
        raise ValueError("Wrong paired inputs")
    base = old["entries"][old["owners"]["no_ease"]]
    if row["drawings"]["no_ease"] != base["drawing"] or row["rules"] != base["rules"]:
        raise ValueError("Comparator drift")
    tags = ["all"]
    if "unseen" in g["tags"]:
        tags.append("unseen")
    if top["target"] != "seen":
        tags.append("novel")
    d = b["drawings"][b["owners"]["joint"]]["free"]["drawing"]
    free = parse_output(compact(d["geometry"]), "geometry")[0]
    gt, truth = reference(ref)
    ng = len(gt.stitches)
    scores = {}
    proof = {}
    for k in ARMS:
        drawing = row["drawings"][k]
        z, tr, p = grade(drawing, gt, truth, None)
        passed = 0
        motion = 0
        own_bad = 0
        if p is not None:
            if drawing["geometry"]["stitches"] != d["geometry"]["stitches"]:
                raise ValueError("Stitch change")
            motion = round(displacement(free, p) * 1000)
            ops = expand(drawing["geometry"], row["rules"])
            own_bad = len(compare(p, ops))
            passed = int(not own_bad)
        n = len(free.stitches) if p is not None else 0
        scores[k] = {
            **{
                m: z[m]
                for m in (
                    "valid",
                    "cut_fail",
                    "complete",
                    "clean",
                    "iou_ppm",
                    "f1_ppm",
                    "matched",
                    "over",
                )
            },
            "safe": z["complete"] * (1 - z["cut_fail"]),
            "rejected": 1 - z["valid"],
            "predicted": n,
            "target": ng,
            "missing": ng - z["matched"],
            "unmatched": n - z["matched"],
            "own_pass": passed,
            "own_bad": own_bad,
            "motion_um": motion,
        }
        proof[k] = tr
    z = scores["no_ease"]
    if (
        z["complete"] != g["scores"]["no_ease"]["complete"]
        or z["matched"] != g["scores"]["no_ease"]["matched"]
        or compact(proof["no_ease"]) != compact(g["proof"]["no_ease"]["initial"])
    ):
        raise ValueError("NoEase replay failed")
    return {"scores": scores, "traces": proof, "tags": tags}


def gate(t, novel_gains):
    full, base = t["full"], t["no_ease"]
    flags = {
        "safe": int(full["safe"] > base["safe"]),
        "controls": int(
            full["safe"] >= max(t[k]["safe"] for k in ("isotropic", "diagonal"))
        ),
        "clean": int(full["clean"] >= base["clean"]),
        "unseen_gain": int(novel_gains > 0),
    }
    for k in ("iou_ppm", "f1_ppm"):
        flags[k] = int(full[k] + 2000 * 500 >= base[k])
    return {**flags, "advance": int(all(flags.values()))}


def tables(rows):
    scores = []
    pairs = []
    totals = {}
    for tag, n in SUPPORT.items():
        part = [r["scores"] for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Lost developments")
        for k in ARMS:
            v = [r[k] for r in part]
            z = {m: sum(s[m] for s in v) for m in v[0]}
            if tag == "all":
                totals[k] = z.copy()
                if z["target"] != 14266 or z["predicted"] > 13992:
                    raise ValueError("Different stitch counts")
            for m in ("iou_ppm", "f1_ppm"):
                z[m + "_sum"] = z[m]
                z[m] = round(z[m] / n)
            z["max_um"] = max(s["motion_um"] for s in v)
            z["motion_um"] = round(z["motion_um"] / z["valid"]) if z["valid"] else -1
            scores.append({"support": tag, "arm": k, "n": n, **z})
            if k == "full":
                continue
            for m in MEASURES:
                diff = [r["full"][m] - r[k][m] for r in part]
                pairs.append(
                    {
                        "support": tag,
                        "vs": k,
                        "metric": m,
                        "n": n,
                        "sum_diff": sum(diff),
                        "higher": sum(x > 0 for x in diff),
                        "lower": sum(x < 0 for x in diff),
                    }
                )
    gains = sum(
        r["scores"]["full"]["safe"] > r["scores"]["no_ease"]["safe"]
        for r in rows
        if "unseen" in r["tags"]
    )
    return {
        "covariance_scores.csv": scores,
        "covariance_pairs.csv": pairs,
        "covariance_gate.csv": [gate(totals, gains)],
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", u) for k, u in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["contour_covariance"][0]
    g = src["typed_construction_grade"][0]
    t = src["full_incidence"][0]
    parent = inputs(root / "cone_grade", "all", "grade_cone")[0]
    if not (
        all(h[k] == v for k, v in LOCK.items())
        and m["sources"]["draw"] == h["draw"] == g["sources"]["draw"]
        and m["sources"]["plans"] == t["sources"]["plans"]
        and t["sources"]["topology"] == g["sources"]["topology"]
        and t["sources"]["cone_grade"] == digest(root / "cone_grade/all/done.json")
        and m["paired"] == digest(paired / "paired.json") == parent["paired"]
        and parent["refs"] == digest(refs)
        and m["plan"] == digest(PLAN)
    ):
        raise ValueError("Parent drift")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": m["plan"],
        "sources": h,
        "helpers": {
            **m["helpers"],
            **g["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "score_coupled_images",
                    "score_stitch_vertex",
                    "guard_cut_geometry",
                )
            ),
        },
    }
    out = root / "covariance_grade"
    out.mkdir(exist_ok=True)
    if published:
        old, index = inputs(out, "all", Path(__file__).stem)
        data = tables([checked(out, index, j) for j in range(1, 501)])
        if meta != old or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Published tables changed")
        print("Verified panel covariance study")
        return
    record_json(out / "protocol.json", meta)
    pilot = None if first else inputs(out, "first", Path(__file__).stem)[1]
    truth = cohort(paired, refs)
    rows = []
    files = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, (_, f) in src.items()}
        items = [checked(root / k, f, i) for k, (_, f) in src.items()]
        r = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": sig,
            **evaluate(items, sig, truth[i - 1]),
        }
        row = json.loads(compact(r))
        if pilot and i in PILOT and row != checked(out, pilot, i):
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        files[name] = digest(out / name)
        if i % 25 == 0 or i == 120:
            print("graded", i, flush=True)
    finish(out, "first" if first else "all", files, {} if first else tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
