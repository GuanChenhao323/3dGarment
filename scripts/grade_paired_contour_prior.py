"""Independently score cross-panel constraints against the original and block controls."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_redraw import FAIL, METRICS, assess, cohort, reference, structure
from marginal_draw import seal
from paired_contour_prior import ARMS, HASHES, PAIRED, PLAN, source
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from stitch_topology import contour_key
from summarize_visual_mates import interval

from sewable.eval.metrics import _geoms, chamfer_2d
from sewable.gen.stitch_program import compact

SOURCES = {
    "ring_draw": "paired_contour_prior",
    "swap_draw": "draw_interface_plans",
    "draw": "draw_conditional_links",
    "swap_checked": "grade_interface_swaps",
    "swap_transfer": "grade_interface_drawings",
    "swap_assignment": "audit_interface_gains",
    "swap_plans": "decode_interface_swaps",
}
PRIOR = "925093ab23cf6f7e4b83ef1b198e9193449d1dd422a76bfee24374922ff3109d"
VERTICAL = "18eef2325a77d7403d068a1810a2efd9b4756ab1ceb69cd592aef6842e87a5c9"
CONTRAST = (
    "complete",
    "t2",
    "strict",
    "verified",
    "joint",
    "exact_verified",
    "exact_joint",
    "t1_fail",
    "iou_ppm",
    "f1_ppm",
)
MOTION = ("start_um", "solve_um", "end_um")


def sleeves(items, gt, names):
    possible = []
    for lr in ("left", "right"):
        a, b = (lr + "_sleeve_" + k for k in ("f", "b"))
        if {a, b} <= set(gt.panels) & set(names):
            possible.append((a, b))
    if not possible:
        return []
    target = {p.name: p.samples for p in _geoms(gt, 2.0, "centroid")}
    rows = [
        {"target_um": round(1000 * chamfer_2d(target[a], target[b]))}
        for a, b in possible
    ]
    for k, item in items.items():
        draw = item["drawing"]
        if draw["status"] != "ok":
            continue
        pat = parse_output(compact(draw["geometry"]), "geometry")[0]
        samples = {
            n: p.samples
            for n, p in zip(names, _geoms(pat, 2.0, "centroid"), strict=True)
        }
        for z, (a, b) in zip(rows, possible, strict=True):

            def cost(i, j, samples=samples):
                return chamfer_2d(samples[i], target[j])

            normal = cost(a, a) + cost(b, b)
            other = cost(a, b) + cost(b, a)
            z[k] = {
                "distance_um": round(1000 * chamfer_2d(samples[a], samples[b])),
                "inverted": int(normal > other + 1e-8),
                "own_um": round(500 * normal),
            }
    return rows


def evaluate(q):
    i, root, ids, ref, keys = q
    r, a, b, g, t, w, p = [
        checked(root / k, {f"case_{i:03d}.json": h}, i) for k, h in ids.items()
    ]
    target = structure(json.loads(ref["geometry_text"]))
    if not (
        all(r["input"][k] == ids[k] for k in ("swap_draw", "draw"))
        and all(t["input"][k] == ids[k] for k in ("swap_draw", "draw", "swap_checked"))
        and w["input"]["swap_transfer"] == ids["swap_transfer"]
        and ids["swap_plans"] == g["input"][0]
        and hashlib.sha256(repr(contour_key(*target)).encode()).hexdigest()
        == g["group"]
        == t["group"]
    ):
        raise ValueError("Different predictions")
    top = g["scores"]["vertical"]
    truth = reference(ref)
    old = source(a, b)
    scores = {"original": t["scores"]["vertical"]}
    proof = {"original": {"owner": "vertical"}}
    if (
        i in PILOT
        and assess(old, ref, truth, target, top)["scores"] != scores["original"]
    ):
        raise ValueError("Replayed control changed")
    items = {"original": old}
    motion = {}
    for k in ARMS[1:]:
        owner = r["owners"][k]
        if owner != k:
            scores[k] = scores[owner]
            proof[k] = {"owner": owner}
            items[k] = items[owner]
        else:
            v = r["entries"][k]
            if (
                v["rules"] != old["rules"]
                or v["drawing"]["geometry"]["stitches"]
                != old["drawing"]["geometry"]["stitches"]
            ):
                raise ValueError("Rewiring")
            result = assess(v, ref, truth, target, top)
            scores[k] = result["scores"]
            proof[k] = result["proof"]
            items[k] = v
        motion[k] = r["motion"].get(owner, dict.fromkeys(MOTION, 0))
    tags = ["all"] + [k for k in ("novel", "unseen") if k in g["tags"]]
    if r["pairs"]:
        tags.append("affected")
    if "gain" in w["tags"] and w["reason"] == "panel":
        tags.append("conflict")
    picks = p["plans"]["vertical"]["picks"]
    names = [k[0] for k, j in zip(keys, picks, strict=True) if len(k) == 1 and j]
    diag = sleeves(items, truth[0], names) if "conflict" in tags else []
    return {
        "rank": i,
        "input": ids,
        "scores": scores,
        "proof": proof,
        "tags": tags,
        "group": g["group"],
        "pairs": len(r["pairs"]),
        "motion": motion,
        "sleeves": diag,
    }


def contrasts(rows):
    keys = [
        (k, c, m)
        for k, c in (
            ("paired", "original"),
            ("paired", "separate"),
            ("separate", "original"),
        )
        for m in CONTRAST
    ]
    data = np.array(
        [[r["scores"][k][m] - r["scores"][c][m] for k, c, m in keys] for r in rows],
        float,
    )
    data /= np.array([1e6 if m.endswith("_ppm") else 1 for k, c, m in keys])
    groups = cluster([r["group"] for r in rows], data)
    pairs = []
    for (k, c, m), u, (avg, lo, hi), b in zip(
        keys, data.T, interval(data), groups, strict=True
    ):
        if avg != b["delta_ppm"] or b["groups"] != 325:
            raise ValueError("Cluster mismatch")
        pairs.append(
            {
                "method": k,
                "control": c,
                "metric": m,
                "higher": int(sum(u > 0)),
                "lower": int(sum(u < 0)),
                "delta_ppm": int(avg),
                "lo_ppm": int(lo),
                "hi_ppm": int(hi),
                "group_lo": b["lo_ppm"],
                "group_hi": b["hi_ppm"],
            }
        )
    return pairs


def gate(scores, pairs):
    def v(k, m, tag="all"):
        (r,) = [r for r in scores if r["method"] == k and r["support"] == tag]
        return r[m]

    def lead(m, sign=1):
        return min(sign * (v("paired", m) - v(c, m)) for c in ARMS[:-1])

    (b,) = [
        r
        for r in pairs
        if (r["method"], r["control"], r["metric"])
        == ("paired", "original", "verified")
    ]
    ci = min(b["lo_ppm"], b["group_lo"])
    fidelity = min(
        r["delta_ppm"]
        for r in pairs
        if r["method"] == "paired" and r["metric"] in ("iou_ppm", "f1_ppm")
    )
    novel = v("paired", "verified", "novel")
    c = lead("complete")
    verified = lead("verified")
    joint = lead("joint")
    cut = lead("t1_fail", -1)
    return {
        "lower_ppm": ci,
        "complete": c,
        "verified": verified,
        "joint": joint,
        "cut_saved": cut,
        "worst_ppm": fidelity,
        "novel": novel,
        "advance": int(
            min(ci, c, verified) > 0 and min(joint, cut) >= 0 and fidelity >= -5000
        ),
    }


def tables(rows):
    scores = []
    for tag, n in (
        ("all", 500),
        ("novel", 42),
        ("unseen", 111),
        ("conflict", 23),
        ("affected", None),
    ):
        g = [r for r in rows if tag in r["tags"]]
        if not g or (n and len(g) != n):
            raise ValueError("Wrong denominator")
        for k in ARMS:
            z = [r["scores"][k] for r in g]
            a = {m: sum(s[m] for s in z) for m in (*METRICS, *FAIL)}
            if sum(
                a[m] for m in (*FAIL, "valid", "relation_rejected", "solver_failed")
            ) != len(g):
                raise ValueError("Omitted rejection")
            for m in ("iou_ppm", "f1_ppm"):
                a[m] = round(a[m] / len(g))
            scores.append({"support": tag, "method": k, "n": len(g), **a})
    pairs = contrasts(rows)
    z = [v for r in rows for v in r["sleeves"]]
    if len(z) != 36:
        raise ValueError("Different exploratory cohort")
    local = []
    for k in ARMS:
        data = [v[k] for v in z if k in v]
        local.append(
            {
                "method": k,
                "n": len(z),
                "drawn": len(data),
                "target_um": round(np.median([v["target_um"] for v in z])),
                "inverted": sum(v["inverted"] for v in data),
                **{
                    m: round(np.median([v[m] for v in data]))
                    for m in ("distance_um", "own_um")
                },
            }
        )
    movement = []
    for k in ARMS[1:]:
        for m in MOTION:
            values = [
                r["motion"][k][m]
                for r in rows
                if "affected" in r["tags"] and r["scores"][k]["valid"]
            ]
            movement.append(
                {
                    "method": k,
                    "metric": m,
                    "n": len(values),
                    "pairs": sum(r["pairs"] for r in rows),
                    "median": round(np.median(values)),
                    "max": max(values),
                }
            )
    return {
        "ring_scores.csv": scores,
        "ring_pairs.csv": pairs,
        "ring_gate.csv": [gate(scores, pairs)],
        "ring_sleeves.csv": local,
        "ring_motion.csv": movement,
    }


def run(root, paired, refs, first, published):
    private(root)
    src = {k: inputs(root / k, "all", s) for k, s in SOURCES.items()}
    hashes = {k: digest(root / k / "all/done.json") for k in src}
    p = src["ring_draw"][0]
    if not (
        hashes["swap_assignment"] == PRIOR
        and hashes["swap_transfer"] == VERTICAL
        and p["sources"] == HASHES == [hashes["swap_draw"], hashes["draw"]]
        and p["plan"] == digest(PLAN)
        and digest(paired / "paired.json") == PAIRED
        and digest(refs) == src["swap_checked"][0]["refs"]
        and p["fit"] == digest(root / "ring_fit/all.json")
        and digest(root / "quadrant_fit/all/done.json")
        == "b23cd1ca29b46d1bb773f4aaeedb4a42a654271ebb5ca51a14ecafafe7bd6e1b"
    ):
        raise ValueError("Invalid source")
    out = root / "ring_grade"
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": hashes,
        "helpers": {
            **p["helpers"],
            **src["swap_transfer"][0]["helpers"],
            **signature(
                (
                    *SOURCES.values(),
                    "grade_redraw",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                )
            ),
        },
        "plan": p["plan"],
    }
    if published:
        prev, idx = inputs(out, "all", Path(__file__).stem)
        if prev != stamp:
            raise ValueError("Source drift")
        rows = [checked(out, idx, i) for i in range(1, 501)]
        for row in rows:
            if row["input"] != {
                k: f[f"case_{row['rank']:03d}.json"] for k, (_, f) in src.items()
            }:
                raise ValueError("Different rank")
        if any(
            render(v) != (out / "all" / k).read_bytes()
            or render(v) != (Path("reports") / k).read_bytes()
            for k, v in tables(rows).items()
        ):
            raise ValueError("Changed report")
        print("Verified all paired decision tables")
        return
    keys = read(root / "quadrant_fit/all/done.json")["keys"]
    truth = cohort(paired, refs)
    tasks = [
        (
            i,
            root,
            {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()},
            truth[i - 1],
            keys,
        )
        for i in (PILOT if first else range(1, 501))
    ]
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp)
    h = digest(out / "protocol.json")
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("spawn")) as pool:
        for row in pool.map(evaluate, tasks, chunksize=1):
            row = json.loads(compact(row))
            i = row["rank"]
            record_json(out / f"case_{i:03d}.json", {**row, "source": h})
            rows.append(row)
            if i % 25 == 0:
                print("graded", i, flush=True)
    t = {} if first else tables(rows)
    seal(out, stamp, rows, first, t)
    for v in t.values():
        print(render(v[:6]).decode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
